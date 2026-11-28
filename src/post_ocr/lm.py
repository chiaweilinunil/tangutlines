"""KenLM character n-gram scoring for the prefix beam search.

One detail matters more than the rest of this file: **KenLM returns log base
10, and CTC scores are natural log.** Mixing them does not crash and does not
look wrong -- it silently rescales the LM weight by ln(10) = 2.303, so a tuned
``alpha`` means something different from what the paper reports and the grid is
searching the wrong neighbourhood. Every score leaving this module is converted
to natural log, once, here.

Scoring is stateful. KenLM carries the n-gram context in an opaque state object,
so extending a prefix by one character costs one transition rather than a rescore
of the whole prefix. That is what keeps an n-gram model affordable inside a beam.

The module is deliberately the only place that imports ``kenlm``:
:mod:`post_ocr.beam` depends on the narrow :class:`~post_ocr.beam.SequenceScorer`
protocol instead, so the search can be tested without the extension built.
"""

from __future__ import annotations

import math
from pathlib import Path

#: KenLM reports log10 probabilities; CTC works in natural log.
LOG10_TO_LN = math.log(10.0)

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


class LanguageModelError(RuntimeError):
    """Raised when KenLM is unavailable or a model file cannot be loaded."""


def kenlm_available() -> bool:
    """Whether the ``kenlm`` Python extension can be imported."""

    try:
        import kenlm  # noqa: F401
    except Exception:
        return False
    return True


def _import_kenlm():
    try:
        import kenlm
    except ImportError as exc:
        raise LanguageModelError(
            "the 'kenlm' Python extension is not installed. Build KenLM and "
            "install its Python bindings, then retry:\n"
            "  pip install https://github.com/kpu/kenlm/archive/master.zip\n"
            "Training an ARPA model additionally needs the 'lmplz' binary from "
            "a full KenLM build."
        ) from exc
    return kenlm


class KenLMScorer:
    """Stateful character n-gram scorer over a KenLM model.

    Tokens are single Tangut characters, matching how the model was trained by
    :mod:`post_ocr.train_lm` (one whitespace-separated character per token).
    """

    def __init__(self, path: str | Path, *, bos: bool = True, eos: bool = True) -> None:
        kenlm = _import_kenlm()
        self.path = Path(path)
        if not self.path.exists():
            raise LanguageModelError(f"language model not found: {self.path}")
        try:
            self._model = kenlm.Model(str(self.path))
        except Exception as exc:
            raise LanguageModelError(f"cannot load {self.path}: {exc}") from exc
        self._kenlm = kenlm
        self.use_bos = bos
        self.use_eos = eos
        self.order = int(self._model.order)
        self._vocabulary: frozenset[str] | None = None
        self._oov = 0
        self._queries = 0

    # -- SequenceScorer ---------------------------------------------------

    def begin_state(self) -> object:
        state = self._kenlm.State()
        if self.use_bos:
            self._model.BeginSentenceWrite(state)
        else:
            self._model.NullContextWrite(state)
        return state

    def score_token(self, state: object, token: str) -> tuple[object, float]:
        """Score one character and return the successor state.

        The returned value is a natural-log conditional probability.
        """

        successor = self._kenlm.State()
        log10 = self._model.BaseScore(state, token, successor)
        self._queries += 1
        if token not in self:
            self._oov += 1
        return successor, log10 * LOG10_TO_LN

    def finish(self, state: object) -> float:
        """End-of-sequence contribution, in natural log."""

        if not self.use_eos:
            return 0.0
        successor = self._kenlm.State()
        return self._model.BaseScore(state, EOS, successor) * LOG10_TO_LN

    # -- diagnostics ------------------------------------------------------

    def __contains__(self, token: str) -> bool:
        return self._vocabulary is not None and token in self._vocabulary

    def set_vocabulary(self, tokens: frozenset[str]) -> None:
        """Record the LM's training vocabulary for OOV accounting.

        KenLM's Python API exposes no vocabulary iterator, so the caller supplies
        the token set written by :mod:`post_ocr.train_lm`. Without it,
        :attr:`oov_rate` reports ``None`` -- unavailable -- rather than a
        misleading zero.
        """

        self._vocabulary = frozenset(tokens)

    @property
    def oov_rate(self) -> float | None:
        """Fraction of scored tokens outside the LM vocabulary, or ``None``.

        ``None`` means no vocabulary was supplied, not that there were no OOVs.
        """

        if not self._queries or self._vocabulary is None:
            return None
        return self._oov / self._queries

    def score_text(self, text: str) -> float:
        """Natural-log score of a whole string, for the sanity check."""

        state = self.begin_state()
        total = 0.0
        for character in text:
            if character.isspace():
                continue
            state, delta = self.score_token(state, character)
            total += delta
        return total + self.finish(state)


def load_scorer(
    path: str | Path,
    *,
    vocabulary: frozenset[str] | None = None,
    bos: bool = True,
    eos: bool = True,
) -> KenLMScorer:
    """Load a KenLM model and attach its vocabulary for OOV accounting."""

    scorer = KenLMScorer(path, bos=bos, eos=eos)
    if vocabulary:
        scorer.set_vocabulary(vocabulary)
    return scorer
