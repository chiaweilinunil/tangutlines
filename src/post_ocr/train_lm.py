"""Prepare character-tokenised LM training text and train a KenLM model.

    python -m post_ocr.train_lm --dataset dataset --output-dir runs/post_ocr/lm

Three things happen, in this order:

1. Training-split transcriptions are extracted, one per **unique logical line**.
   Not one per rendered image: a line appears once per layout/font/tier variant,
   so counting images would weight every n-gram by how many times the builder
   happened to render it. That inflates nothing uniformly and is simply not the
   corpus.
2. Each line is rewritten as whitespace-separated characters, which is how KenLM
   is made to model characters rather than words, and corpus statistics are
   reported (spec sections 4-5) together with the OCR-vocabulary comparison.
3. ``lmplz`` is invoked when available, otherwise the exact command is printed.

**Validation and test transcriptions are never read.** The split filter is the
single most important line in this file: an LM trained on evaluation text would
make the decoding gain meaningless.

On a corpus this small (~94k characters) ``lmplz`` usually cannot estimate
Kneser-Ney discounts at order 5, because almost every 5-gram is a singleton and
the estimator needs n-grams of count 3 and 4. ``--discount-fallback`` is passed
by default for that reason; without it the run dies with "Could not calculate
Kneser-Ney discounts".
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from crnn_ctc.data import read_manifest

DEFAULT_ORDER = 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset", help="directory with manifest.csv")
    parser.add_argument(
        "--split", default="train", help="split to read; must not be val or test"
    )
    parser.add_argument("--output-dir", default="runs/post_ocr/lm")
    parser.add_argument(
        "--order", type=int, default=DEFAULT_ORDER, help="n-gram order for lmplz"
    )
    parser.add_argument(
        "--discount-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pass --discount_fallback to lmplz (needed on small corpora)",
    )
    parser.add_argument(
        "--binary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also build a KenLM binary with build_binary when available",
    )
    parser.add_argument(
        "--vocab-json",
        default=None,
        help="optional runs/<model>/vocab.json to compare against the LM vocabulary",
    )
    return parser


def extract_lines(dataset: str | Path, split: str) -> list[str]:
    """Unique logical-line transcriptions for one split, in manifest order.

    ``line_id`` lives in the manifest's trailing columns rather than on the
    dataclass, and it is the correct deduplication key: two rows sharing a
    ``line_id`` are the same text rendered differently. Falling back to the text
    itself is safe here because identical text is exactly what we want to drop.
    """

    samples = read_manifest(dataset, split=split)
    seen: set[str] = set()
    texts: list[str] = []
    for sample in samples:
        if not sample.text:
            continue
        key = sample.metadata.get("line_id") or sample.text
        if key in seen:
            continue
        seen.add(key)
        texts.append(sample.text)
    return texts


def tokenise(text: str) -> list[str]:
    """One token per non-space character, matching the OCR label space."""

    return [character for character in text if not character.isspace()]


def corpus_statistics(texts: list[str]) -> dict:
    counter: Counter[str] = Counter()
    n_lines = 0
    for text in texts:
        tokens = tokenise(text)
        if not tokens:
            continue
        n_lines += 1
        counter.update(tokens)
    return {
        "lines": n_lines,
        "tokens": sum(counter.values()),
        "types": len(counter),
        "vocabulary": sorted(counter),
        "frequencies": dict(counter.most_common()),
    }


def compare_vocabularies(lm_types: set[str], vocab_json: str | Path) -> dict:
    """Count OCR output classes the LM never saw (spec section 5).

    An OCR class absent from LM training is reachable by the decoder but scored
    by KenLM as ``<unk>``, so the LM actively penalises it. That interaction is
    worth reporting rather than discovering in the error analysis.
    """

    payload = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    chars = payload.get("chars") or payload.get("characters") or []
    ocr_types = {c for c in chars if isinstance(c, str) and c}
    missing = sorted(ocr_types - lm_types)
    return {
        "ocr_classes": len(ocr_types),
        "lm_types": len(lm_types),
        "ocr_absent_from_lm": len(missing),
        "ocr_absent_examples": [f"U+{ord(c):04X}" for c in missing[:20]],
        "lm_absent_from_ocr": len(lm_types - ocr_types),
    }


def run_lmplz(
    text_path: Path, arpa_path: Path, order: int, discount_fallback: bool
) -> bool:
    """Train an ARPA model. Returns False when ``lmplz`` is unavailable."""

    lmplz = shutil.which("lmplz")
    command = [
        lmplz or "lmplz",
        "-o",
        str(order),
        "--text",
        str(text_path),
        "--arpa",
        str(arpa_path),
    ]
    if discount_fallback:
        command.append("--discount_fallback")
    if lmplz is None:
        print("\nlmplz not found on PATH. Train the model with:\n", file=sys.stderr)
        print("  " + " ".join(command), file=sys.stderr)
        return False
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return True


def run_build_binary(arpa_path: Path, binary_path: Path) -> bool:
    build_binary = shutil.which("build_binary")
    command = [build_binary or "build_binary", str(arpa_path), str(binary_path)]
    if build_binary is None:
        print("\nbuild_binary not found on PATH. Convert with:\n", file=sys.stderr)
        print("  " + " ".join(command), file=sys.stderr)
        return False
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.split in {"val", "test"}:
        parser.error(
            f"refusing to train a language model on the {args.split!r} split; "
            "the LM must come from training transcriptions only"
        )
    if args.order < 1:
        parser.error("--order must be positive")

    texts = extract_lines(args.dataset, args.split)
    if not texts:
        parser.error(f"no transcriptions found for split {args.split!r}")

    statistics = corpus_statistics(texts)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text_path = output_dir / f"{args.split}_lm_char.txt"
    with text_path.open("w", encoding="utf-8", newline="\n") as handle:
        for text in texts:
            tokens = tokenise(text)
            if tokens:
                handle.write(" ".join(tokens) + "\n")

    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "order": args.order,
        "lines": statistics["lines"],
        "tokens": statistics["tokens"],
        "types": statistics["types"],
        "text": str(text_path),
    }
    if args.vocab_json:
        report["vocabulary_comparison"] = compare_vocabularies(
            set(statistics["vocabulary"]), args.vocab_json
        )

    print(json.dumps({k: v for k, v in report.items()}, ensure_ascii=False, indent=2))

    # The token list is what KenLM cannot tell us later; persist it so the
    # decoder can report an honest OOV rate instead of None.
    (output_dir / "lm_vocabulary.json").write_text(
        json.dumps(
            {
                "types": statistics["types"],
                "vocabulary": statistics["vocabulary"],
                "frequencies": statistics["frequencies"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    arpa_path = output_dir / f"tangut_{args.order}gram.arpa"
    trained = run_lmplz(text_path, arpa_path, args.order, args.discount_fallback)
    if trained and args.binary:
        run_build_binary(arpa_path, output_dir / f"tangut_{args.order}gram.bin")

    (output_dir / "lm_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
