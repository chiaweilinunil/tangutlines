"""Sparse top-k cache of a CTC model's per-frame output distribution.

Storing the dense lattice is not an option. The test split is 6,984 samples at a
mean of 169 frames over 2,694 classes, which is 12.7 GB in float32 and 6.3 GB in
float16 -- unusable, particularly through a Drive mount.

The decoder does not need the dense lattice. Prefix beam search over a
2,694-class vocabulary must restrict each frame to its top-k visual candidates
anyway, so the cache stores exactly what the search can consume:

    top-k log-probabilities and their class indices
    the blank log-probability, always, whether or not it made the top k
    the log-sum-exp of the discarded tail

At k=50 that is 358 MB for test and 89 MB for val. The tail term costs four
bytes per frame and buys something worth having: the truncation becomes
measurable instead of assumed, so a paper can report how much probability mass
the search never saw rather than claiming it was negligible.

Truncation does not bias the *ranking*. Every hypothesis alive at frame t is
multiplied by a probability drawn from frame t, so renormalising a frame scales
every beam score by one shared constant and leaves the ordering untouched. The
tail matters only as a diagnostic, and as the reason a class outside the top k
can never be emitted at that frame.

Layout on disk is a single ``.npz``. Frames of all samples are concatenated and
indexed by ``offsets``, which avoids both ragged object arrays and one file per
sample:

    offsets       int64   [n + 1]            frame span of sample i
    topk_logp     float32 [frames, k]        descending within a frame
    topk_index    int16   [frames, k]        class ids; vocab must be < 32768
    blank_logp    float32 [frames]
    residual_logp float32 [frames]           log-sum-exp of the discarded tail
    sample_id     unicode [n]
    file_name     unicode [n]
    text          unicode [n]                reference, empty when unavailable
    meta          unicode scalar             JSON: vocab, checkpoint, split, k
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: ``topk_index`` is int16 to halve the largest array in the file.
MAX_CLASSES = 32768

CACHE_SUFFIX = ".npz"


class CacheError(RuntimeError):
    """Raised when a cache file is unreadable or internally inconsistent."""


@dataclass(frozen=True)
class FrameBlock:
    """The per-frame distribution of one sample, already truncated to top-k."""

    topk_logp: np.ndarray  # float32 [T, k]
    topk_index: np.ndarray  # int16   [T, k]
    blank_logp: np.ndarray  # float32 [T]
    residual_logp: np.ndarray  # float32 [T]

    @property
    def n_frames(self) -> int:
        return int(self.topk_logp.shape[0])


class CacheWriter:
    """Accumulate per-sample frame blocks, then write one ``.npz``.

    Samples are held in memory as float32/int16 blocks. At k=50 a full test
    split is a few hundred megabytes, which is why this buffers rather than
    streams: a single contiguous write through a Drive mount is far cheaper
    than 6,984 appends.
    """

    def __init__(self, k: int, num_classes: int, blank_index: int = 0) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        if num_classes <= 1:
            raise ValueError("num_classes must include blank and at least one label")
        if num_classes > MAX_CLASSES:
            raise ValueError(
                f"num_classes {num_classes} exceeds the int16 index limit "
                f"{MAX_CLASSES}; widen topk_index before raising the vocabulary"
            )
        if not 0 <= blank_index < num_classes:
            raise ValueError("blank_index out of range")
        self.k = min(k, num_classes - 1)
        self.num_classes = num_classes
        self.blank_index = blank_index
        self._sample_ids: list[str] = []
        self._file_names: list[str] = []
        self._texts: list[str] = []
        self._blocks: list[FrameBlock] = []

    def __len__(self) -> int:
        return len(self._sample_ids)

    def add(
        self,
        sample_id: str,
        file_name: str,
        text: str,
        log_probabilities: np.ndarray,
    ) -> None:
        """Truncate one sample's ``[T, num_classes]`` log-probabilities to top-k.

        ``log_probabilities`` must already be normalised over classes (the CRNN
        head applies ``log_softmax``) and must exclude padding frames.
        """

        matrix = np.asarray(log_probabilities, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"expected [T, C] log-probabilities, got {matrix.shape}")
        if matrix.shape[1] != self.num_classes:
            raise ValueError(
                f"expected {self.num_classes} classes, got {matrix.shape[1]}"
            )
        if matrix.shape[0] == 0:
            raise ValueError(f"sample {sample_id!r} has no frames")

        blank = matrix[:, self.blank_index].copy()

        # Rank the non-blank classes only: blank is stored in its own column, so
        # letting it also occupy a top-k slot would waste one candidate per frame
        # and make `k` mean different things on confident and uncertain frames.
        labels = np.delete(matrix, self.blank_index, axis=1)
        label_ids = np.delete(np.arange(self.num_classes), self.blank_index)

        # argpartition is O(C) per frame against O(C log C) for a full sort; only
        # the k retained columns are then ordered.
        cut = np.argpartition(-labels, self.k - 1, axis=1)[:, : self.k]
        rows = np.arange(labels.shape[0])[:, None]
        chosen = labels[rows, cut]
        order = np.argsort(-chosen, axis=1)
        cut = cut[rows, order]
        topk_logp = labels[rows, cut].astype(np.float32)
        topk_index = label_ids[cut].astype(np.int16)

        # Everything the search will never see, kept as one number per frame.
        if self.k >= labels.shape[1]:
            # Every non-blank class was retained, so the tail is provably empty.
            # Deriving it by subtraction instead would leave float residue near
            # 1e-8 and make `discarded_mass` look nonzero when it is not.
            residual = np.full(matrix.shape[0], -np.inf, dtype=np.float32)
        else:
            total = _logsumexp(labels, axis=1)
            kept = _logsumexp(topk_logp, axis=1)
            residual = _log_diff_exp(total, kept).astype(np.float32)

        self._sample_ids.append(sample_id)
        self._file_names.append(file_name)
        self._texts.append(text)
        self._blocks.append(FrameBlock(topk_logp, topk_index, blank, residual))

    def write(self, path: str | Path, meta: dict | None = None) -> Path:
        """Write the cache atomically and return the final path."""

        if not self._blocks:
            raise CacheError("refusing to write an empty cache")
        destination = Path(path)
        if destination.suffix != CACHE_SUFFIX:
            destination = destination.with_suffix(CACHE_SUFFIX)
        destination.parent.mkdir(parents=True, exist_ok=True)

        lengths = [block.n_frames for block in self._blocks]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        payload = {
            "offsets": offsets,
            "topk_logp": np.concatenate([b.topk_logp for b in self._blocks]),
            "topk_index": np.concatenate([b.topk_index for b in self._blocks]),
            "blank_logp": np.concatenate([b.blank_logp for b in self._blocks]),
            "residual_logp": np.concatenate([b.residual_logp for b in self._blocks]),
            "sample_id": np.array(self._sample_ids, dtype=np.str_),
            "file_name": np.array(self._file_names, dtype=np.str_),
            "text": np.array(self._texts, dtype=np.str_),
            "meta": np.array(
                json.dumps(
                    {
                        **(meta or {}),
                        "k": self.k,
                        "num_classes": self.num_classes,
                        "blank_index": self.blank_index,
                        "n_samples": len(self._blocks),
                        "n_frames": int(offsets[-1]),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                dtype=np.str_,
            ),
        }

        # Write beside the target and rename, so an interrupted write cannot
        # leave a half-file that later looks loadable. The temporary name keeps
        # the .npz suffix because np.savez appends one otherwise.
        temporary = destination.with_name(destination.name + ".tmp.npz")
        np.savez(temporary, **payload)
        temporary.replace(destination)
        return destination


class LogitCache:
    """Read-only view over a cache written by :class:`CacheWriter`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            self._data = np.load(self.path, allow_pickle=False)
        except Exception as exc:  # pragma: no cover - surfaced to the CLI
            raise CacheError(f"cannot read cache {self.path}: {exc}") from exc

        required = (
            "offsets",
            "topk_logp",
            "topk_index",
            "blank_logp",
            "residual_logp",
            "sample_id",
            "file_name",
            "text",
            "meta",
        )
        missing = [name for name in required if name not in self._data]
        if missing:
            raise CacheError(f"cache {self.path} is missing arrays: {missing}")

        self.meta = json.loads(str(self._data["meta"]))
        self.offsets = self._data["offsets"]
        self.sample_ids = [str(x) for x in self._data["sample_id"]]
        self.file_names = [str(x) for x in self._data["file_name"]]
        self.texts = [str(x) for x in self._data["text"]]

        n = len(self.sample_ids)
        if len(self.offsets) != n + 1:
            raise CacheError(
                f"cache {self.path}: {len(self.offsets)} offsets for {n} samples"
            )
        if int(self.offsets[-1]) != int(self._data["topk_logp"].shape[0]):
            raise CacheError(f"cache {self.path}: offsets disagree with frame count")

    def __len__(self) -> int:
        return len(self.sample_ids)

    @property
    def k(self) -> int:
        return int(self.meta["k"])

    @property
    def num_classes(self) -> int:
        return int(self.meta["num_classes"])

    @property
    def blank_index(self) -> int:
        return int(self.meta.get("blank_index", 0))

    @property
    def chars(self) -> tuple[str, ...]:
        """Vocabulary characters as recorded by the dumping checkpoint."""

        return tuple(self.meta.get("chars", ()))

    def block(self, index: int, k: int | None = None) -> FrameBlock:
        """Frames of sample ``index``, optionally narrowed to the first ``k``.

        Narrowing here rather than at dump time is what lets one cache serve a
        whole ``token_topk`` sweep.
        """

        start, stop = int(self.offsets[index]), int(self.offsets[index + 1])
        width = self.k if k is None else min(k, self.k)
        if width <= 0:
            raise ValueError("k must be positive")
        return FrameBlock(
            self._data["topk_logp"][start:stop, :width],
            self._data["topk_index"][start:stop, :width],
            self._data["blank_logp"][start:stop],
            self._data["residual_logp"][start:stop],
        )

    def discarded_mass(self) -> float:
        """Mean probability mass excluded by top-k truncation, over all frames.

        Reported so the approximation is auditable. A value near zero means the
        cache is effectively lossless for the search.
        """

        residual = self._data["residual_logp"]
        return float(np.exp(residual).mean())


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return (peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))).squeeze(
        axis
    )


def _log_diff_exp(larger: np.ndarray, smaller: np.ndarray) -> np.ndarray:
    """``log(exp(larger) - exp(smaller))``, clamped for the degenerate case.

    ``larger`` is a log-sum-exp over a superset of ``smaller``'s terms, so the
    difference is non-negative in exact arithmetic; floating point can still
    produce a hair below zero when the tail is empty.
    """

    difference = np.expm1(np.minimum(smaller - larger, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = larger + np.log(-difference)
    return np.where(np.isfinite(result), result, -np.inf)
