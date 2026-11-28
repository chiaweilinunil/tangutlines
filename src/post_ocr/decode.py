"""Decode a cached CTC lattice and write evaluator-compatible predictions.

    # greedy, the reference condition
    python -m post_ocr.decode --cache runs/post_ocr/test.npz \
        --decoder greedy --output runs/post_ocr/greedy.jsonl

    # search alone, no linguistic prior
    python -m post_ocr.decode --cache runs/post_ocr/test.npz \
        --decoder beam --beam-width 25 --token-topk 20 \
        --output runs/post_ocr/beam.jsonl

    # search plus a Tangut character n-gram
    python -m post_ocr.decode --cache runs/post_ocr/test.npz \
        --decoder beam --lm runs/post_ocr/lm/tangut_5gram.bin \
        --alpha 0.2 --beta 1.0 --output runs/post_ocr/beam_lm.jsonl

Output is the JSONL contract ``evaluate.py`` already enforces -- one record per
cached sample, with ``sample_id`` and ``file_name`` -- so the existing strict
scorer produces the CER and its per-tier, per-layout and per-font breakdowns.
Nothing about scoring is reimplemented here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crnn_ctc.common import levenshtein

from .beam import decode_beam, decode_greedy
from .cache import LogitCache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="cache written by dump_logits")
    parser.add_argument("--output", required=True, help="destination predictions.jsonl")
    parser.add_argument("--decoder", choices=("greedy", "beam"), default="beam")
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument(
        "--token-topk",
        type=int,
        default=None,
        help="candidates per frame; defaults to the cache's k",
    )
    parser.add_argument("--lm", default=None, help="KenLM .arpa or .bin")
    parser.add_argument(
        "--lm-vocabulary",
        default=None,
        help="lm_vocabulary.json from train_lm, for honest OOV accounting",
    )
    parser.add_argument("--alpha", type=float, default=0.0, help="LM weight")
    parser.add_argument("--beta", type=float, default=0.0, help="length bonus")
    parser.add_argument("--prune-logp", type=float, default=-12.0)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def load_lm_vocabulary(path: str | Path | None) -> frozenset[str] | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return frozenset(payload.get("vocabulary", ()))


def decode_cache(
    cache: LogitCache,
    *,
    decoder: str,
    beam_width: int,
    token_topk: int | None,
    scorer=None,
    alpha: float = 0.0,
    beta: float = 0.0,
    prune_logp: float = -12.0,
    limit: int | None = None,
) -> list[str]:
    """Decode every cached sample and return predictions in cache order."""

    chars = cache.chars
    count = len(cache) if limit is None else min(limit, len(cache))
    predictions: list[str] = []
    for index in range(count):
        block = cache.block(index, k=token_topk)
        if decoder == "greedy":
            predictions.append(decode_greedy(block, chars, cache.blank_index))
        else:
            predictions.append(
                decode_beam(
                    block,
                    chars,
                    beam_width=beam_width,
                    token_topk=token_topk,
                    scorer=scorer,
                    alpha=alpha,
                    beta=beta,
                    prune_logp=prune_logp,
                ).text
            )
    return predictions


def micro_cer(references: list[str], predictions: list[str]) -> float | None:
    """Corpus-level micro-CER, or ``None`` when the cache carries no references."""

    total = sum(len(reference) for reference in references)
    if total == 0:
        return None
    edits = sum(
        levenshtein(reference, prediction)
        for reference, prediction in zip(references, predictions)
    )
    return edits / total


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.beam_width <= 0:
        parser.error("--beam-width must be positive")
    if args.token_topk is not None and args.token_topk <= 0:
        parser.error("--token-topk must be positive")
    if args.decoder == "greedy" and args.lm:
        parser.error("--lm requires --decoder beam; greedy cannot use a language model")

    cache = LogitCache(args.cache)

    scorer = None
    if args.lm:
        from .lm import load_scorer

        scorer = load_scorer(
            args.lm, vocabulary=load_lm_vocabulary(args.lm_vocabulary)
        )
        if args.alpha == 0.0:
            print(
                "warning: --lm supplied with --alpha 0.0, so the language model "
                "cannot affect the result",
                flush=True,
            )

    predictions = decode_cache(
        cache,
        decoder=args.decoder,
        beam_width=args.beam_width,
        token_topk=args.token_topk,
        scorer=scorer,
        alpha=args.alpha,
        beta=args.beta,
        prune_logp=args.prune_logp,
        limit=args.limit,
    )

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for index, prediction in enumerate(predictions):
            handle.write(
                json.dumps(
                    {
                        "sample_id": cache.sample_ids[index],
                        "file_name": cache.file_names[index],
                        "prediction": prediction,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    temporary.replace(destination)

    references = cache.texts[: len(predictions)]
    summary = {
        "output": str(destination),
        "samples": len(predictions),
        "decoder": args.decoder,
        "cache_discarded_mass": round(cache.discarded_mass(), 6),
    }
    if args.decoder == "beam":
        summary.update(
            beam_width=args.beam_width,
            token_topk=args.token_topk or cache.k,
            alpha=args.alpha,
            beta=args.beta,
            lm=args.lm,
        )
    cer = micro_cer(references, predictions) if any(references) else None
    if cer is not None:
        summary["micro_cer"] = round(cer, 6)
        summary["note"] = "indicative only; evaluate.py is the reporting scorer"
    if scorer is not None and scorer.oov_rate is not None:
        summary["lm_oov_rate"] = round(scorer.oov_rate, 6)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
