"""Oracle-beam analysis: can the language model possibly help?

    python -m post_ocr.oracle --cache runs/post_ocr/test.npz \
        --beam-width 25 --output runs/post_ocr/oracle.json

This is a validity check to run *before* believing any LM result. An n-gram model
rescores hypotheses the search produced; it cannot invent one. So the ceiling on
any reranking gain is the fraction of lines whose reference transcription appears
somewhere in the beam.

Three numbers come out:

``oracle_hit_rate``   lines whose reference is anywhere in the beam. If this is
                      near zero, no LM weight can help and a measured "gain" is
                      almost certainly a length-bias artefact rather than
                      linguistic knowledge.
``top1_rate``         lines the search already ranks first. The reranking
                      headroom is the gap between this and the hit rate.
``oracle_cer``        CER if an omniscient reranker always picked the best
                      hypothesis in the beam -- the floor no LM can beat at this
                      beam width.

A large hit rate with a much lower oracle CER is the situation in which adding a
language model is worth doing at all.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crnn_ctc.common import levenshtein

from .beam import decode_beam
from .cache import LogitCache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", default=None, help="destination JSON report")
    parser.add_argument("--beam-width", type=int, default=25)
    parser.add_argument("--token-topk", type=int, default=20)
    parser.add_argument("--prune-logp", type=float, default=-12.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--examples", type=int, default=0, help="print this many worked examples"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.beam_width <= 0:
        parser.error("--beam-width must be positive")

    cache = LogitCache(args.cache)
    if not any(cache.texts):
        parser.error("the cache carries no reference texts; the oracle needs them")

    chars = cache.chars
    count = len(cache) if args.limit is None else min(args.limit, len(cache))

    hits = top1 = 0
    oracle_edits = top1_edits = reference_characters = 0
    ranks: list[int] = []
    printed = 0

    for index in range(count):
        reference = cache.texts[index]
        result = decode_beam(
            cache.block(index, k=args.token_topk),
            chars,
            beam_width=args.beam_width,
            token_topk=args.token_topk,
            prune_logp=args.prune_logp,
            return_beam=True,
        )
        texts = result.beam_texts
        reference_characters += len(reference)
        top1_edits += levenshtein(reference, result.text)

        if reference in texts:
            hits += 1
            rank = texts.index(reference) + 1
            ranks.append(rank)
            if rank == 1:
                top1 += 1
        best = min((levenshtein(reference, candidate) for candidate in texts), default=len(reference))
        oracle_edits += best

        if printed < args.examples:
            printed += 1
            position = texts.index(reference) + 1 if reference in texts else None
            print(f"\n--- {cache.sample_ids[index]} ---")
            print(f"  reference : {reference}")
            print(f"  top-1     : {result.text}")
            print(f"  reference in beam at rank: {position}")
            for candidate, score in result.hypotheses[:5]:
                marker = " <-- reference" if candidate == reference else ""
                print(f"    {score:10.3f}  {candidate}{marker}")

    report = {
        "cache": str(args.cache),
        "split": cache.meta.get("split"),
        "samples": count,
        "beam_width": args.beam_width,
        "token_topk": args.token_topk,
        "oracle_hit_rate": round(hits / count, 6) if count else 0.0,
        "top1_rate": round(top1 / count, 6) if count else 0.0,
        "mean_rank_when_present": round(sum(ranks) / len(ranks), 3) if ranks else None,
        "top1_cer": round(top1_edits / reference_characters, 6)
        if reference_characters
        else None,
        "oracle_cer": round(oracle_edits / reference_characters, 6)
        if reference_characters
        else None,
    }
    print("\n" + json.dumps(report, indent=2))
    if report["oracle_hit_rate"] == 0.0:
        print(
            "\nThe reference never appears in the beam. No language-model weight "
            "can recover it at this beam width, so any CER change from --alpha is "
            "a length or search artefact, not linguistic knowledge.",
            flush=True,
        )
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
