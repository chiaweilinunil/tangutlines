"""Cache invariants: truncation must be faithful, ordered, and auditable."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from post_ocr.cache import CacheError, CacheWriter, LogitCache

CLASSES = 40
K = 8


def log_softmax(matrix: np.ndarray) -> np.ndarray:
    peak = matrix.max(axis=1, keepdims=True)
    shifted = matrix - peak
    return (shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))).astype(
        np.float32
    )


class CacheRoundTripTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "cache.npz"
        rng = np.random.default_rng(11)
        self.truth: dict[str, np.ndarray] = {}
        writer = CacheWriter(k=K, num_classes=CLASSES)
        for index in range(6):
            frames = int(rng.integers(3, 15))
            matrix = log_softmax(rng.normal(size=(frames, CLASSES)) * 3.0)
            sample_id = f"s-{index}"
            writer.add(sample_id, f"horizontal/{sample_id}.png", "ref", matrix)
            self.truth[sample_id] = matrix
        writer.write(self.path, meta={"chars": ["x", "y"], "split": "val"})
        self.cache = LogitCache(self.path)

    def test_metadata(self) -> None:
        self.assertEqual(len(self.cache), 6)
        self.assertEqual(self.cache.k, K)
        self.assertEqual(self.cache.num_classes, CLASSES)
        self.assertEqual(self.cache.blank_index, 0)
        self.assertEqual(self.cache.chars, ("x", "y"))
        self.assertEqual(self.cache.meta["split"], "val")

    def test_blank_is_exact(self) -> None:
        for index, sample_id in enumerate(self.cache.sample_ids):
            block = self.cache.block(index)
            expected = self.truth[sample_id][:, 0]
            np.testing.assert_allclose(block.blank_logp, expected, atol=1e-6)

    def test_topk_values_indices_and_order(self) -> None:
        for index, sample_id in enumerate(self.cache.sample_ids):
            block = self.cache.block(index)
            reference = self.truth[sample_id]
            for frame in range(block.n_frames):
                labels = reference[frame, 1:]
                expected = np.sort(labels)[::-1][:K]
                actual = block.topk_logp[frame]
                np.testing.assert_allclose(actual, expected, atol=1e-5)
                self.assertTrue(np.all(np.diff(actual) <= 1e-6), "not descending")
                self.assertNotIn(0, block.topk_index[frame], "blank leaked into top-k")
                np.testing.assert_allclose(
                    reference[frame, block.topk_index[frame]], actual, atol=1e-5
                )

    def test_residual_reconstructs_the_full_mass(self) -> None:
        for index, sample_id in enumerate(self.cache.sample_ids):
            block = self.cache.block(index)
            reference = self.truth[sample_id]
            for frame in range(block.n_frames):
                total = np.log(np.exp(reference[frame, 1:]).sum())
                kept = np.log(np.exp(block.topk_logp[frame]).sum())
                recovered = np.logaddexp(kept, block.residual_logp[frame])
                self.assertAlmostEqual(float(total), float(recovered), places=3)

    def test_narrowing_k_at_read_time(self) -> None:
        full = self.cache.block(0)
        narrow = self.cache.block(0, k=3)
        self.assertEqual(narrow.topk_logp.shape[1], 3)
        np.testing.assert_allclose(narrow.topk_logp, full.topk_logp[:, :3])
        # Narrowing beyond what was stored clamps rather than raising.
        self.assertEqual(self.cache.block(0, k=999).topk_logp.shape[1], K)

    def test_discarded_mass_is_reported(self) -> None:
        self.assertGreaterEqual(self.cache.discarded_mass(), 0.0)
        self.assertLessEqual(self.cache.discarded_mass(), 1.0)


class CacheEdgeCaseTest(unittest.TestCase):
    def test_exhaustive_k_discards_nothing(self) -> None:
        writer = CacheWriter(k=CLASSES, num_classes=CLASSES)
        rng = np.random.default_rng(3)
        writer.add("s", "f", "t", log_softmax(rng.normal(size=(5, CLASSES))))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full.npz"
            cache = LogitCache(writer.write(path))
            # k is clamped to the non-blank class count, and the tail is empty.
            self.assertEqual(cache.k, CLASSES - 1)
            self.assertTrue(np.all(np.isneginf(cache.block(0).residual_logp)))
            self.assertEqual(cache.discarded_mass(), 0.0)

    def test_rejects_wrong_class_count(self) -> None:
        writer = CacheWriter(k=4, num_classes=CLASSES)
        with self.assertRaises(ValueError):
            writer.add("s", "f", "t", np.zeros((3, CLASSES + 1), dtype=np.float32))

    def test_rejects_empty_sample_and_empty_cache(self) -> None:
        writer = CacheWriter(k=4, num_classes=CLASSES)
        with self.assertRaises(ValueError):
            writer.add("s", "f", "t", np.zeros((0, CLASSES), dtype=np.float32))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CacheError):
                writer.write(Path(directory) / "empty.npz")

    def test_rejects_vocabulary_beyond_int16(self) -> None:
        with self.assertRaises(ValueError):
            CacheWriter(k=4, num_classes=40000)


if __name__ == "__main__":
    unittest.main()
