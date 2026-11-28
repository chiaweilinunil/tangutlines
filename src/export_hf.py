"""Stage the released checkpoints for upload to the Hugging Face Hub.

For each model in models/<name>/<name>.pt, writes hf_release/<name>/:

  <name>.pt          the checkpoint without optimizer and RNG state, and with
                     absolute paths shortened; loads with the existing
                     predict.py and load_checkpoint()
  model.safetensors  the weights alone, loadable without unpickling
  config.json        architecture, preprocessing, metrics, training epoch/seed
  vocab.json         the vocabulary stored in the checkpoint

and copies models/MODEL_CARD.md to hf_release/README.md. Upload with:

    hf upload <user>/<repo> hf_release . --private
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("crnn_ctc", "svtr_ctc")
# Keys written by train.py for resuming; not needed for inference.
TRAINING_ONLY = ("optimizer_state_dict", "rng_state")
UNSCRUBBED = ("model_state_dict", "vocabulary")
CONFIG_KEYS =("format_version", "model", "preprocessing", "metrics", "software")


def to_json(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def scrub_paths(value, changes: list, where: str = ""):
    """Return value with absolute paths cut to their last two components.

    train.py stores vars(args), so --dataset and --output-dir are saved as
    absolute paths that reveal the local user name and directory layout.
    Inference never reads them.
    """
    if isinstance(value, dict):
        return {key: scrub_paths(item, changes, f"{where}.{key}" if where else str(key))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub_paths(item, changes, f"{where}[{index}]")
                           for index, item in enumerate(value))
    if isinstance(value, str) and Path(value).is_absolute() and len(Path(value).parts) > 2:
        short = "/".join(Path(value).parts[-2:])
        changes.append((where, value, short))
        return short
    return value


def export(name: str, models_dir: Path, out_dir: Path) -> None:
    source = models_dir / name / f"{name}.pt"
    payload = torch.load(source, map_location="cpu", weights_only=False)
    changes: list = []
    slim = {
        key: value if key in UNSCRUBBED else scrub_paths(value, changes, key)
        for key, value in payload.items()
        if key not in TRAINING_ONLY
    }
    destination = out_dir / name
    destination.mkdir(parents=True, exist_ok=True)

    torch.save(slim, destination / f"{name}.pt")

    state = {key: value.contiguous() for key, value in slim["model_state_dict"].items()}
    save_file(state, destination / "model.safetensors", metadata={"format": "pt"})
    reloaded = load_file(destination / "model.safetensors")
    if reloaded.keys() != state.keys() or not all(
        torch.equal(reloaded[key], state[key]) for key in state
    ):
        raise RuntimeError(f"{name}: safetensors round trip changed the weights")

    config = {key: slim[key] for key in CONFIG_KEYS if key in slim}
    training = slim.get("training", {})
    config["training"] = {key: training[key] for key in ("epoch", "seed") if key in training}
    (destination / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=to_json) + "\n",
        encoding="utf-8",
    )

    vocabulary = slim["vocabulary"]
    (destination / "vocab.json").write_text(
        json.dumps(vocabulary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shipped = models_dir / name / "vocab.json"
    if shipped.exists() and json.loads(shipped.read_text(encoding="utf-8")) != vocabulary:
        print(f"WARNING {name}: models/{name}/vocab.json differs from the checkpoint's "
              "vocabulary; hf_release uses the checkpoint's.")

    parameters = sum(tensor.numel() for tensor in state.values())
    print(f"{name}: {parameters:,} parameters; dropped {[k for k in TRAINING_ONLY if k in payload]}")
    print(f"  {source.stat().st_size / 1e6:.1f} MB -> "
          f"{(destination / f'{name}.pt').stat().st_size / 1e6:.1f} MB .pt, "
          f"{(destination / 'model.safetensors').stat().st_size / 1e6:.1f} MB .safetensors")
    for where, old, new in changes:
        print(f"  path {where}: {old!r} -> {new!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--out", default=str(ROOT / "hf_release"))
    parser.add_argument("--card", default=str(ROOT / "models" / "MODEL_CARD.md"))
    args = parser.parse_args(argv)

    models_dir, out_dir, card = Path(args.models), Path(args.out), Path(args.card)
    for name in MODELS:
        export(name, models_dir, out_dir)
    if card.exists():
        shutil.copyfile(card, out_dir / "README.md")
        print(f"model card: {card} -> {out_dir / 'README.md'}")
    else:
        print(f"WARNING: no model card at {card}; the Hub repo will have no README.md",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
