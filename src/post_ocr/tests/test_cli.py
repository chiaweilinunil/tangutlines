"""Command-line contracts, split guards, and the KenLM boundary.

The guards are the point of this file. Two mistakes would quietly invalidate a
reported result -- training the language model on evaluation text, and tuning
decoder hyperparameters on the test split -- so both must fail loudly rather than
work.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from post_ocr import decode as decode_cli
from post_ocr import lm as lm_module
from post_ocr import oracle as oracle_cli
from post_ocr import train_lm, tune
from post_ocr.cache import CacheWriter

CLASSES = 8
CHARS = ("A", "B", "C", "D", "E", "F")


def build_cache(path: Path, split: str, samples: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    writer = CacheWriter(k=CLASSES - 1, num_classes=CLASSES)
    for index in range(samples):
        frames = int(rng.integers(4, 9))
        raw = rng.normal(size=(frames, CLASSES)) * 2.0
        peak = raw.max(axis=1, keepdims=True)
        logp = raw - peak - np.log(np.exp(raw - peak).sum(axis=1, keepdims=True))
        writer.add(
            f"{split}-{index:04d}",
            f"horizontal/{split}-{index:04d}.png",
            "AB",
            logp.astype(np.float32),
        )
    return writer.write(path, meta={"chars": list(CHARS), "split": split})


class TokenisationTest(unittest.TestCase):
    def test_one_token_per_non_space_character(self) -> None:
        self.assertEqual(train_lm.tokenise("AB C"), ["A", "B", "C"])
        self.assertEqual(train_lm.tokenise("  "), [])

    def test_corpus_statistics(self) -> None:
        stats = train_lm.corpus_statistics(["AB", "ABC", "", "  "])
        self.assertEqual(stats["lines"], 2)
        self.assertEqual(stats["tokens"], 5)
        self.assertEqual(stats["types"], 3)
        self.assertEqual(stats["vocabulary"], ["A", "B", "C"])

    def test_vocabulary_comparison_counts_absent_ocr_classes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "vocab.json"
            vocab.write_text(json.dumps({"chars": ["A", "B", "Z"]}), encoding="utf-8")
            report = train_lm.compare_vocabularies({"A", "B"}, vocab)
        self.assertEqual(report["ocr_classes"], 3)
        self.assertEqual(report["ocr_absent_from_lm"], 1)
        self.assertEqual(report["ocr_absent_examples"], [f"U+{ord('Z'):04X}"])


class SplitGuardTest(unittest.TestCase):
    """An LM trained on val/test would make the decoding gain meaningless."""

    def test_train_lm_refuses_validation_and_test(self) -> None:
        for split in ("val", "test"):
            with self.subTest(split=split), self.assertRaises(SystemExit):
                train_lm.main(
                    ["--dataset", "dataset", "--split", split, "--output-dir", "/tmp/x"]
                )

    def test_tune_refuses_a_test_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = build_cache(Path(directory) / "test.npz", "test")
            with self.assertRaises(SystemExit):
                tune.main(["--cache", str(path)])

    def test_tune_accepts_a_test_cache_only_when_forced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = build_cache(Path(directory) / "test.npz", "test")
            status = tune.main(
                [
                    "--cache",
                    str(path),
                    "--allow-test-cache",
                    "--betas",
                    "0.0",
                    "--beam-widths",
                    "3",
                    "--token-topks",
                    "3",
                ]
            )
        self.assertEqual(status, 0)


class DecodeContractTest(unittest.TestCase):
    def test_writes_one_record_per_sample_with_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = build_cache(Path(directory) / "test.npz", "test")
            output = Path(directory) / "predictions.jsonl"
            status = decode_cli.main(
                ["--cache", str(cache), "--decoder", "greedy", "--output", str(output)]
            )
            self.assertEqual(status, 0)
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(len(records), 4)
        for record in records:
            self.assertEqual(
                sorted(record), ["file_name", "prediction", "sample_id"]
            )
        self.assertEqual(len({r["sample_id"] for r in records}), 4)

    def test_greedy_rejects_a_language_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = build_cache(Path(directory) / "test.npz", "test")
            with self.assertRaises(SystemExit):
                decode_cli.main(
                    [
                        "--cache",
                        str(cache),
                        "--decoder",
                        "greedy",
                        "--lm",
                        "missing.bin",
                        "--output",
                        str(Path(directory) / "p.jsonl"),
                    ]
                )

    def test_beam_output_is_also_a_valid_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = build_cache(Path(directory) / "test.npz", "test")
            output = Path(directory) / "beam.jsonl"
            status = decode_cli.main(
                [
                    "--cache",
                    str(cache),
                    "--decoder",
                    "beam",
                    "--beam-width",
                    "5",
                    "--token-topk",
                    "3",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(status, 0)


class OracleTest(unittest.TestCase):
    def test_reports_hit_rate_and_oracle_cer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = build_cache(Path(directory) / "val.npz", "val")
            report = Path(directory) / "oracle.json"
            status = oracle_cli.main(
                [
                    "--cache",
                    str(cache),
                    "--beam-width",
                    "8",
                    "--token-topk",
                    "4",
                    "--output",
                    str(report),
                ]
            )
            self.assertEqual(status, 0)
            payload = json.loads(report.read_text(encoding="utf-8"))
        for field in ("oracle_hit_rate", "top1_rate", "top1_cer", "oracle_cer"):
            self.assertIn(field, payload)
        # An omniscient reranker can never do worse than the search's own top-1.
        self.assertLessEqual(payload["oracle_cer"], payload["top1_cer"] + 1e-9)


class KenLMBoundaryTest(unittest.TestCase):
    def test_absent_kenlm_raises_an_actionable_error(self) -> None:
        if lm_module.kenlm_available():
            self.skipTest("kenlm is installed; the failure path cannot be exercised")
        with self.assertRaises(lm_module.LanguageModelError) as caught:
            lm_module.KenLMScorer("nonexistent.bin")
        self.assertIn("kenlm", str(caught.exception).lower())

    @unittest.skipUnless(lm_module.kenlm_available(), "kenlm is not installed")
    def test_missing_model_file_is_reported(self) -> None:
        with self.assertRaises(lm_module.LanguageModelError):
            lm_module.KenLMScorer("definitely-not-a-model.bin")

    def test_log10_conversion_constant(self) -> None:
        # A wrong constant here silently rescales alpha by 2.303.
        self.assertAlmostEqual(lm_module.LOG10_TO_LN, 2.302585092994046, places=12)


if __name__ == "__main__":
    unittest.main()
