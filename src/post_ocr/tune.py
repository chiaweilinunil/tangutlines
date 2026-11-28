"""Grid-search the decoder hyperparameters on the validation cache.

    python -m post_ocr.tune --cache runs/post_ocr/val.npz \
        --lm runs/post_ocr/lm/tangut_5gram.bin \
        --output runs/post_ocr/tuning.json

The test cache must never be passed here. The chosen configuration is frozen and
applied to test exactly once, which is the whole reason tuning lives in its own
command with its own guard rather than as a flag on ``decode``.

``--subset`` scores a prefix of the cache instead of all of it. A 36-point
alpha/beta grid over the full 1,740-sample validation split is roughly an hour;
a 400-sample subset makes the first pass a few minutes, after which the short
list can be rescored on everything. Ranking on a subset and reporting on the
full split would be a silent error, so the subset size is recorded in the output.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from .cache import LogitCache
from .decode import decode_cache, load_lm_vocabulary, micro_cer

DEFAULT_ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
DEFAULT_BETAS = (-1.0, 0.0, 0.5, 1.0, 2.0, 3.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="validation cache")
    parser.add_argument("--output", default=None, help="destination JSON report")
    parser.add_argument("--lm", default=None, help="KenLM .arpa or .bin")
    parser.add_argument("--lm-vocabulary", default=None)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--betas", type=float, nargs="+", default=list(DEFAULT_BETAS))
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[25])
    parser.add_argument("--token-topks", type=int, nargs="+", default=[20])
    parser.add_argument("--prune-logp", type=float, default=-12.0)
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="score only the first N samples (recorded in the report)",
    )
    parser.add_argument(
        "--allow-test-cache",
        action="store_true",
        help="override the refusal to tune on a cache whose split is test",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cache = LogitCache(args.cache)
    split = str(cache.meta.get("split", ""))
    if split == "test" and not args.allow_test_cache:
        parser.error(
            "this cache is the test split; tuning on it would invalidate the "
            "reported result. Pass --allow-test-cache only for a deliberate "
            "diagnostic that will not be published."
        )
    if not any(cache.texts):
        parser.error("the cache carries no reference texts, so CER cannot be computed")

    scorer = None
    if args.lm:
        from .lm import load_scorer

        scorer = load_scorer(args.lm, vocabulary=load_lm_vocabulary(args.lm_vocabulary))
    alphas = list(args.alphas) if scorer is not None else [0.0]
    if scorer is None and any(a != 0.0 for a in args.alphas):
        print(
            "no --lm supplied, so alpha is held at 0.0 and only beta, beam width "
            "and token-topk are searched",
            flush=True,
        )

    count = len(cache) if args.subset is None else min(args.subset, len(cache))
    references = cache.texts[:count]

    # Greedy is grid-independent, so it is scored once as the reference row.
    greedy = decode_cache(cache, decoder="greedy", beam_width=1, token_topk=None,
                          limit=count)
    rows = [
        {
            "decoder": "greedy",
            "cer": round(micro_cer(references, greedy) or 0.0, 6),
        }
    ]

    grid = list(itertools.product(args.beam_widths, args.token_topks, alphas, args.betas))
    print(f"scoring {len(grid)} configurations over {count} samples", flush=True)
    for position, (width, topk, alpha, beta) in enumerate(grid, start=1):
        started = time.perf_counter()
        predictions = decode_cache(
            cache,
            decoder="beam",
            beam_width=width,
            token_topk=topk,
            scorer=scorer,
            alpha=alpha,
            beta=beta,
            prune_logp=args.prune_logp,
            limit=count,
        )
        cer = micro_cer(references, predictions) or 0.0
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "decoder": "beam",
                "beam_width": width,
                "token_topk": topk,
                "alpha": alpha,
                "beta": beta,
                "cer": round(cer, 6),
                "seconds": round(elapsed, 2),
            }
        )
        print(
            f"  [{position}/{len(grid)}] width={width} topk={topk} "
            f"alpha={alpha} beta={beta} -> CER {cer:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    beams = [row for row in rows if row["decoder"] == "beam"]
    best = min(beams, key=lambda row: row["cer"]) if beams else None
    report = {
        "cache": str(args.cache),
        "split": split,
        "samples_scored": count,
        "samples_available": len(cache),
        "subset": args.subset is not None,
        "lm": args.lm,
        "greedy_cer": rows[0]["cer"],
        "best": best,
        "results": rows,
    }
    print("\n" + json.dumps({"greedy_cer": rows[0]["cer"], "best": best}, indent=2))
    if args.subset is not None:
        print(
            f"\nNOTE: ranked on {count} of {len(cache)} samples. Rescore the short "
            "list on the full split before freezing.",
            flush=True,
        )
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
