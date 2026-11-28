"""Beam search correctness, verified against exhaustive path enumeration.

The decisive test is :meth:`BruteForceTest.test_matches_exhaustive_enumeration`:
for small lattices every CTC path is enumerated, collapsed, and its probability
summed per label sequence, giving the exact most probable labelling. A prefix
beam search with a generous width must find it. Everything else in this file is a
property that would still hold if the search were subtly wrong, so the brute-force
comparison is the one to keep working.
"""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from post_ocr.beam import decode_beam, decode_greedy
from post_ocr.cache import FrameBlock

CHARS = ("A", "B", "C")
BLANK = 0
UNK = 1
CLASSES = 2 + len(CHARS)
SYMBOL = {UNK: "�", 2: "A", 3: "B", 4: "C"}
INDEX = {value: key for key, value in SYMBOL.items()}


def log_softmax(matrix: np.ndarray) -> np.ndarray:
    peak = matrix.max(axis=1, keepdims=True)
    shifted = matrix - peak
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def make_block(log_probabilities: np.ndarray) -> FrameBlock:
    """Build a FrameBlock directly, retaining every non-blank class."""

    matrix = np.asarray(log_probabilities, dtype=np.float32)
    labels = matrix[:, 1:]
    order = np.argsort(-labels, axis=1)
    rows = np.arange(labels.shape[0])[:, None]
    return FrameBlock(
        topk_logp=labels[rows, order].astype(np.float32),
        topk_index=(order + 1).astype(np.int16),
        blank_logp=matrix[:, BLANK].astype(np.float32),
        residual_logp=np.full(matrix.shape[0], -np.inf, dtype=np.float32),
    )


def collapse(path: tuple[int, ...]) -> tuple[int, ...]:
    output: list[int] = []
    previous = -1
    for index in path:
        if index != previous:
            if index != BLANK:
                output.append(index)
            previous = index
    return tuple(output)


def exact_distribution(log_probabilities: np.ndarray) -> dict[tuple[int, ...], float]:
    frames = log_probabilities.shape[0]
    accumulated: dict[tuple[int, ...], float] = {}
    for path in itertools.product(range(CLASSES), repeat=frames):
        score = sum(log_probabilities[t, path[t]] for t in range(frames))
        key = collapse(path)
        accumulated[key] = float(np.logaddexp(accumulated.get(key, -np.inf), score))
    return accumulated


def key_of(text: str) -> tuple[int, ...]:
    return tuple(INDEX[character] for character in text)


class BruteForceTest(unittest.TestCase):
    def test_matches_exhaustive_enumeration(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(120):
            frames = int(rng.integers(2, 7))
            matrix = log_softmax(rng.normal(size=(frames, CLASSES)) * rng.uniform(0.5, 4.0))
            exact = exact_distribution(matrix)
            best = max(exact, key=exact.get)
            decoded = decode_beam(
                make_block(matrix), CHARS, beam_width=200, prune_logp=-1e9
            ).text
            # Ties are legitimate; a strictly worse labelling is not.
            self.assertGreaterEqual(
                exact.get(key_of(decoded), -np.inf),
                exact[best] - 1e-9,
                msg=f"beam chose {decoded!r} over a strictly better labelling",
            )

    def test_never_worse_than_greedy(self) -> None:
        rng = np.random.default_rng(19)
        for _ in range(120):
            frames = int(rng.integers(3, 9))
            matrix = log_softmax(rng.normal(size=(frames, CLASSES)) * rng.uniform(0.5, 4.0))
            exact = exact_distribution(matrix)
            block = make_block(matrix)
            greedy = decode_greedy(block, CHARS)
            beam = decode_beam(block, CHARS, beam_width=200, prune_logp=-1e9).text
            self.assertGreaterEqual(
                exact.get(key_of(beam), -np.inf),
                exact.get(key_of(greedy), -np.inf) - 1e-9,
            )


class RepeatHandlingTest(unittest.TestCase):
    """A doubled character is only reachable through an intervening blank."""

    def _peaked(self, frames: list[int]) -> FrameBlock:
        matrix = np.full((len(frames), CLASSES), -20.0)
        for position, index in enumerate(frames):
            matrix[position, index] = -0.01
        return make_block(log_softmax(matrix))

    def test_blank_separated_repeat_yields_two_characters(self) -> None:
        block = self._peaked([2, BLANK, 2])
        self.assertEqual(decode_beam(block, CHARS, beam_width=50, prune_logp=-1e9).text, "AA")

    def test_adjacent_repeat_collapses(self) -> None:
        block = self._peaked([2, 2, 2])
        self.assertEqual(decode_beam(block, CHARS, beam_width=50, prune_logp=-1e9).text, "A")

    def test_greedy_agrees_on_both(self) -> None:
        self.assertEqual(decode_greedy(self._peaked([2, BLANK, 2]), CHARS), "AA")
        self.assertEqual(decode_greedy(self._peaked([2, 2, 2]), CHARS), "A")


class StubScorer:
    """Deterministic scorer used in place of KenLM.

    Rewards a target string one character at a time, which is enough to prove
    that LM scores reach the ranking function and that ``alpha`` gates them.
    """

    def __init__(self, target: str, reward: float = 5.0) -> None:
        self.target = target
        self.reward = reward

    def begin_state(self) -> object:
        return ""

    def score_token(self, state: object, token: str) -> tuple[object, float]:
        prefix = str(state) + token
        good = self.target.startswith(prefix)
        return prefix, (self.reward if good else -self.reward)

    def finish(self, state: object) -> float:
        return 0.0


class ScorerIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        # A flat lattice: the visual model has no opinion, so the LM decides.
        rng = np.random.default_rng(5)
        self.matrix = log_softmax(rng.normal(size=(6, CLASSES)) * 0.05)
        self.block = make_block(self.matrix)

    def test_alpha_zero_is_identical_to_no_scorer(self) -> None:
        without = decode_beam(self.block, CHARS, beam_width=30, prune_logp=-1e9).text
        with_zero = decode_beam(
            self.block,
            CHARS,
            beam_width=30,
            prune_logp=-1e9,
            scorer=StubScorer("ABC"),
            alpha=0.0,
        ).text
        self.assertEqual(without, with_zero)

    def test_scorer_steers_the_output(self) -> None:
        steered = decode_beam(
            self.block,
            CHARS,
            beam_width=30,
            prune_logp=-1e9,
            scorer=StubScorer("ABCABC"),
            alpha=1.0,
            beta=1.0,
        ).text
        self.assertTrue(
            "ABCABC".startswith(steered[: len(steered)]) or steered.startswith("AB"),
            msg=f"language model did not steer the search: {steered!r}",
        )

    def test_beta_controls_length(self) -> None:
        short = decode_beam(
            self.block, CHARS, beam_width=30, prune_logp=-1e9, beta=-6.0
        ).text
        long = decode_beam(
            self.block, CHARS, beam_width=30, prune_logp=-1e9, beta=6.0
        ).text
        self.assertLess(len(short), len(long))


class BeamApiTest(unittest.TestCase):
    def test_return_beam_is_ranked_and_contains_the_winner(self) -> None:
        rng = np.random.default_rng(2)
        block = make_block(log_softmax(rng.normal(size=(5, CLASSES))))
        result = decode_beam(block, CHARS, beam_width=10, prune_logp=-1e9, return_beam=True)
        self.assertGreater(len(result.hypotheses), 1)
        scores = [score for _, score in result.hypotheses]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(result.hypotheses[0][0], result.text)

    def test_rejects_invalid_widths(self) -> None:
        block = make_block(log_softmax(np.zeros((3, CLASSES))))
        with self.assertRaises(ValueError):
            decode_beam(block, CHARS, beam_width=0)
        with self.assertRaises(ValueError):
            decode_beam(block, CHARS, token_topk=0)

    def test_unknown_class_renders_as_replacement_character(self) -> None:
        matrix = np.full((2, CLASSES), -20.0)
        matrix[:, UNK] = -0.01
        matrix[1, BLANK] = -0.005
        block = make_block(log_softmax(matrix))
        self.assertIn("�", decode_beam(block, CHARS, beam_width=10, prune_logp=-1e9).text)


if __name__ == "__main__":
    unittest.main()
