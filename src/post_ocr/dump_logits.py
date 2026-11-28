"""Cache a trained CTC checkpoint's per-frame distribution for one split.

    python -m post_ocr.dump_logits --dataset dataset --split val \
        --checkpoint runs/crnn_ctc/best.pt --output runs/post_ocr/val.npz

This is the only GPU step in the post-OCR pipeline. Every decoder and LM
experiment afterwards reads the cache, so a full alpha/beta sweep costs no
inference at all.

Preprocessing is taken from the checkpoint, exactly as ``predict.py`` does it,
including the 90-degree rotation of vertical columns. Reproducing that by hand
here would be the obvious way to make cached logits silently disagree with the
model's own predictions.

Padding is stripped per sample using the model's ``output_lengths``, so a short
line in a wide batch does not carry frames of padding into the cache.
"""

from __future__ import annotations

import argparse
import importlib
import json

import torch
from torch.utils.data import DataLoader

from crnn_ctc.common import resolve_device, seed_everything
from crnn_ctc.data import (
    TangutLineDataset,
    make_collate_fn,
    read_manifest,
)

# The version-tolerant loader is generic; ``svtr_ctc`` merely happens to be
# where it lives, the same way ``svtr_ctc.predict`` reads its batches from
# ``crnn_ctc.data``.
from svtr_ctc.common import torch_load

from .cache import CacheWriter

DEFAULT_K = 50

# Everything downstream of this module consumes a CTC lattice rather than a
# network, so post-OCR is architecture-neutral by construction. The loaders are
# not: each validates its own architecture tag and rebuilds its own module.
_LOADER_MODULES = {
    "CRNN": "crnn_ctc.common",
    "SVTR-CTC": "svtr_ctc.common",
}

# SVTR masks right-padding out of its attention and needs the unpadded widths to
# do it. They are optional in its signature and default to the padded width,
# which would quietly let a short line's batch companions change its logits.
# CRNN takes the images alone.
_FORWARD_NEEDS_WIDTHS = {"SVTR-CTC"}


def load_any_checkpoint(path, map_location="cpu"):
    """Load either baseline's checkpoint, dispatching on its recorded tag.

    Returns ``(model, vocabulary, payload, architecture)``. The file is read
    twice -- once to learn which loader to call, once by that loader -- which
    costs a second or two against the minutes of inference that follow, and is
    much safer than duplicating each module's validation here.
    """

    payload = torch_load(path, map_location=map_location)
    model_spec = payload.get("model")
    architecture = model_spec.get("architecture") if isinstance(model_spec, dict) else None
    module_name = _LOADER_MODULES.get(architecture)
    if module_name is None:
        raise SystemExit(
            f"{path}: cannot cache logits for architecture {architecture!r}; "
            f"expected one of {sorted(_LOADER_MODULES)}"
        )
    module = importlib.import_module(module_name)
    model, vocabulary, payload = module.load_checkpoint(path, map_location=map_location)
    return model, vocabulary, payload, architecture


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset", help="directory with manifest.csv")
    parser.add_argument("--checkpoint", required=True, help="trusted best.pt or last.pt")
    parser.add_argument("--output", required=True, help="destination .npz cache")
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--layouts", nargs="+", choices=("horizontal", "vertical"), default=None
    )
    parser.add_argument("--tiers", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke-test subset")
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help="candidates retained per frame; caps token_topk at decode time",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument(
        "--height", type=int, default=None, help="override the checkpoint height"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error("--k must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    model, vocabulary, checkpoint, architecture = load_any_checkpoint(
        args.checkpoint, map_location="cpu"
    )
    needs_widths = architecture in _FORWARD_NEEDS_WIDTHS
    preprocessing = checkpoint.get("preprocessing", {})
    height = args.height or preprocessing.get("height")
    if not isinstance(height, int) or height <= 0:
        parser.error("checkpoint has no valid preprocessing height; pass --height")
    pad_to_multiple = int(preprocessing.get("pad_to_multiple", 4))

    samples = read_manifest(
        args.dataset,
        split=args.split,
        layouts=args.layouts,
        tiers=args.tiers,
        limit=args.limit,
    )
    if not samples:
        parser.error("the selected split is empty")

    dataset = TangutLineDataset(samples, vocabulary=None, height=height)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=make_collate_fn(pad_to_multiple),
        pin_memory=device.type == "cuda",
    )
    model.to(device).eval()

    writer = CacheWriter(
        k=args.k,
        num_classes=vocabulary.size,
        blank_index=vocabulary.blank_index,
    )
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            image_widths = batch["image_widths"]
            # [T, B, C] log-probabilities; the head already applies log_softmax.
            # Argument list matches each baseline's own predict.py exactly, so a
            # cached lattice reproduces that model's reported greedy CER.
            log_probabilities = (
                model(images, image_widths) if needs_widths else model(images)
            ).cpu()
            lengths = model.output_lengths(image_widths)
            for position, sample_id in enumerate(batch["sample_ids"]):
                frames = int(lengths[position])
                if frames <= 0:
                    raise SystemExit(
                        f"sample {sample_id!r} yields {frames} CTC frames; "
                        "the crop is too narrow for this architecture"
                    )
                writer.add(
                    sample_id,
                    batch["file_names"][position],
                    batch["texts"][position],
                    log_probabilities[:frames, position, :].numpy(),
                )

    destination = writer.write(
        args.output,
        meta={
            "chars": list(vocabulary.chars),
            "dataset": str(args.dataset),
            "split": args.split,
            "checkpoint": str(args.checkpoint),
            # A cache separated from the directory it was written to is
            # otherwise identifiable only by a checkpoint path that may since
            # have been overwritten.
            "architecture": architecture,
            "layouts": args.layouts,
            "tiers": args.tiers,
            "height": height,
            "pad_to_multiple": pad_to_multiple,
            "unk_index": vocabulary.unk_index,
        },
    )
    print(
        json.dumps(
            {
                "output": str(destination),
                "samples": len(writer),
                "k": writer.k,
                "num_classes": vocabulary.size,
                "size_mb": round(destination.stat().st_size / 1e6, 1),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
