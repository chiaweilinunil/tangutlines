"""CTC prefix beam search, optionally scored by a character n-gram LM.

Why prefix beam search rather than plain beam search over paths: many CTC paths
collapse to the same label sequence, so scoring paths independently splits the
probability of one transcription across dozens of alignments. Prefix beam search
sums them, which is what makes the comparison against greedy meaningful.

Each surviving prefix carries two probabilities, following Hannun et al. (2014):

    p_blank     paths yielding this prefix whose last frame emitted blank
    p_nonblank  paths yielding this prefix whose last frame emitted its last label

The split is what lets the search decide whether a repeated class continues the
previous character or writes a new one. Collapsing them would make ``AA``
unreachable.

Per frame, for each prefix and each candidate class c:

    c is blank          p_blank[prefix]      += (p_blank + p_nonblank) * p(c)
    c == prefix[-1]     p_nonblank[prefix]   += p_nonblank * p(c)      (continues)
                        p_nonblank[prefix+c] += p_blank    * p(c)      (new label)
    otherwise           p_nonblank[prefix+c] += (p_blank + p_nonblank) * p(c)

All arithmetic is in log space; probabilities are combined with logaddexp.

The LM enters only where a prefix actually grows, and its running score is
carried on the prefix rather than recomputed, so an n-gram model costs one state
transition per extension. The ranking key is

    log(p_blank + p_nonblank) + alpha * lm_logp + beta * len(prefix)

with beta compensating a well-known failure mode: LM log-probabilities are
negative and accumulate per character, so a positive alpha alone silently
rewards short transcriptions and shows up as deletions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np

from .cache import FrameBlock

NEG_INF = -float("inf")


class SequenceScorer(Protocol):
    """Minimal LM contract the search depends on.

    Deliberately narrow so :mod:`post_ocr.beam` never imports a language-model
    library: production uses KenLM via :mod:`post_ocr.lm`, and the tests drive
    the identical interface with a stub.
    """

    def begin_state(self) -> object:
        """Return the scoring state for an empty prefix."""

    def score_token(self, state: object, token: str) -> tuple[object, float]:
        """Return ``(next_state, log10_or_ln_score)`` for appending ``token``."""

    def finish(self, state: object) -> float:
        """Return any end-of-sequence contribution for a completed prefix."""


@dataclass
class _Hypothesis:
    """One prefix and everything needed to extend and rank it."""

    p_blank: float = NEG_INF
    p_nonblank: float = NEG_INF
    lm_logp: float = 0.0
    lm_state: object = None

    def total(self) -> float:
        return _logaddexp(self.p_blank, self.p_nonblank)


@dataclass
class BeamResult:
    """Decoded output plus the diagnostics the oracle analysis needs."""

    text: str
    hypotheses: list[tuple[str, float]] = field(default_factory=list)

    @property
    def beam_texts(self) -> list[str]:
        return [text for text, _ in self.hypotheses]


def decode_greedy(block: FrameBlock, chars: Sequence[str], blank_index: int = 0) -> str:
    """Best-path decoding from a truncated cache.

    Reads the argmax from the cached top-1 candidate versus blank, which is exact
    despite truncation: the frame maximum is either blank or the first top-k
    entry, and both are always present.
    """

    output: list[str] = []
    previous = -1
    for t in range(block.n_frames):
        best_label = int(block.topk_index[t, 0])
        if block.blank_logp[t] >= block.topk_logp[t, 0]:
            index = blank_index
        else:
            index = best_label
        if index != previous:
            if index != blank_index:
                output.append(_symbol(chars, index))
            previous = index
    return "".join(output)


def decode_beam(
    block: FrameBlock,
    chars: Sequence[str],
    *,
    beam_width: int = 25,
    token_topk: int | None = None,
    scorer: SequenceScorer | None = None,
    alpha: float = 0.0,
    beta: float = 0.0,
    prune_logp: float = -12.0,
    return_beam: bool = False,
) -> BeamResult:
    """Prefix beam search over one cached sample.

    ``prune_logp`` drops candidate classes whose frame log-probability is below
    the threshold. With 2,694 classes most frames have a handful of plausible
    labels and a long flat tail; skipping the tail is a large constant-factor
    saving and cannot change the result unless the beam is already hopeless.

    ``scorer`` of ``None`` gives search with no linguistic prior -- the middle
    condition of the ablation, and the one that isolates search from language.
    """

    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    width = block.topk_logp.shape[1] if token_topk is None else min(
        token_topk, block.topk_logp.shape[1]
    )
    if width <= 0:
        raise ValueError("token_topk must be positive")

    empty: tuple[int, ...] = ()
    start = _Hypothesis(p_blank=0.0, p_nonblank=NEG_INF, lm_logp=0.0)
    start.lm_state = scorer.begin_state() if scorer is not None else None
    beams: dict[tuple[int, ...], _Hypothesis] = {empty: start}

    for t in range(block.n_frames):
        blank_logp = float(block.blank_logp[t])
        candidates = block.topk_index[t, :width]
        candidate_logp = block.topk_logp[t, :width]
        keep = candidate_logp >= prune_logp
        if not keep.any():
            # Degenerate frame: keep the single best label so the search cannot
            # stall on a frame where blank dominates everything.
            keep = np.zeros_like(candidate_logp, dtype=bool)
            keep[0] = True
        candidates = candidates[keep]
        candidate_logp = candidate_logp[keep]

        nxt: dict[tuple[int, ...], _Hypothesis] = {}

        for prefix, hypothesis in beams.items():
            combined = hypothesis.total()

            # Blank keeps the prefix and never touches the LM.
            entry = nxt.get(prefix)
            if entry is None:
                entry = _Hypothesis(
                    lm_logp=hypothesis.lm_logp, lm_state=hypothesis.lm_state
                )
                nxt[prefix] = entry
            entry.p_blank = _logaddexp(entry.p_blank, combined + blank_logp)

            last = prefix[-1] if prefix else -1

            for index, logp in zip(candidates.tolist(), candidate_logp.tolist()):
                if index == last:
                    # Repeat with no intervening blank: same prefix, and the
                    # only route is through p_nonblank.
                    entry.p_nonblank = _logaddexp(
                        entry.p_nonblank, hypothesis.p_nonblank + logp
                    )
                    # A genuine second copy of the character requires the path
                    # to have passed through blank, hence p_blank here.
                    source = hypothesis.p_blank + logp
                else:
                    source = combined + logp
                if source == NEG_INF:
                    continue

                extended = prefix + (index,)
                child = nxt.get(extended)
                if child is None:
                    if scorer is None:
                        lm_state, lm_logp = None, 0.0
                    else:
                        lm_state, delta = scorer.score_token(
                            hypothesis.lm_state, _symbol(chars, index)
                        )
                        lm_logp = hypothesis.lm_logp + delta
                    child = _Hypothesis(lm_logp=lm_logp, lm_state=lm_state)
                    nxt[extended] = child
                child.p_nonblank = _logaddexp(child.p_nonblank, source)

        beams = _prune(nxt, beam_width, alpha, beta)

    ranked = sorted(
        beams.items(),
        key=lambda item: _score(item[0], item[1], alpha, beta, scorer, final=True),
        reverse=True,
    )
    best = ranked[0][0] if ranked else empty
    text = "".join(_symbol(chars, index) for index in best)
    if not return_beam:
        return BeamResult(text=text)
    return BeamResult(
        text=text,
        hypotheses=[
            (
                "".join(_symbol(chars, i) for i in prefix),
                _score(prefix, hypothesis, alpha, beta, scorer, final=True),
            )
            for prefix, hypothesis in ranked
        ],
    )


def _prune(
    beams: dict[tuple[int, ...], _Hypothesis],
    beam_width: int,
    alpha: float,
    beta: float,
) -> dict[tuple[int, ...], _Hypothesis]:
    if len(beams) <= beam_width:
        return beams
    ranked = sorted(
        beams.items(),
        key=lambda item: _score(item[0], item[1], alpha, beta, None, final=False),
        reverse=True,
    )
    return dict(ranked[:beam_width])


def _score(
    prefix: tuple[int, ...],
    hypothesis: _Hypothesis,
    alpha: float,
    beta: float,
    scorer: SequenceScorer | None,
    *,
    final: bool,
) -> float:
    """Ranking key: visual evidence, weighted LM, and a length bonus."""

    total = hypothesis.total()
    if total == NEG_INF:
        return NEG_INF
    lm_logp = hypothesis.lm_logp
    if final and scorer is not None and prefix:
        lm_logp += scorer.finish(hypothesis.lm_state)
    return total + alpha * lm_logp + beta * len(prefix)


def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _symbol(chars: Sequence[str], index: int) -> str:
    """Map a class index to its character.

    Index 0 is the CTC blank and index 1 the train-derived unknown class, so the
    characters recorded by the checkpoint begin at index 2 -- the same offset
    ``CTCVocabulary`` uses. An out-of-range index yields the replacement
    character rather than raising, matching the greedy decoder's behaviour.
    """

    position = index - 2
    if 0 <= position < len(chars):
        return chars[position]
    return "�"
