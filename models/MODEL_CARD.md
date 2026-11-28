---
license: TODO  # choose before making the repo public, e.g. cc-by-4.0, mit, apache-2.0
language:
- txg
library_name: pytorch
pipeline_tag: image-to-text
tags:
- ocr
- text-recognition
- tangut
- historical-documents
- ctc
metrics:
- cer
---

# TangutLines OCR baselines

Two CTC line recognizers for Tangut script. Each reads one line image, horizontal
or vertical, and outputs Unicode Tangut text. They were released with the PACLIC 2026
paper *TangutLines*. Code, dataset, and evaluation tools are on
[GitHub](https://github.com/chiaweilinunil/paclic_2026_tangut).

| Model | Encoder | Parameters | CER | Exact-line accuracy |
| --- | --- | ---: | ---: | ---: |
| CRNN-CTC | ResNet-18 + 2-layer BiLSTM | 15.7 M | 12.77% | 48.63% |
| SVTR-CTC | SVTR, local then global mixing | 2.5 M | 11.06% | 48.97% |

Scores are on the 7,800-image synthetic test split of TangutLines: 780 held-out lines,
each rendered in five typefaces and two layouts, across four degradation tiers.
Punctuation is removed from references and outputs before scoring.
Breakdowns by tier, typeface, layout, and source work are in
[`eval/`](https://github.com/chiaweilinunil/paclic_2026_tangut/tree/main/eval).

## Files

Each of `crnn_ctc/` and `svtr_ctc/` contains:

| File | Contents |
| --- | --- |
| `model.safetensors` | weights |
| `config.json` | architecture, preprocessing, validation metrics at the saved epoch |
| `vocab.json` | 2,683 output symbols: 2,676 Tangut characters and 7 CJK punctuation marks. Index 0 is the CTC blank, 1 is unknown. |
| `crnn_ctc.pt` / `svtr_ctc.pt` | weights and metadata in the format the GitHub code loads. This is a pickle, so load it only if you trust this repository. |

## Usage

```bash
git clone https://github.com/chiaweilinunil/paclic_2026_tangut.git
cd paclic_2026_tangut
pip install torch torchvision pillow numpy opencv-python fonttools tqdm safetensors huggingface_hub
hf download chiaweilinguistics/tangutlines-ocr --include "svtr_ctc/*" --local-dir models
```

Load with the repository code:

```python
import sys
sys.path.insert(0, "src")
from svtr_ctc.common import load_checkpoint

model, vocabulary, checkpoint = load_checkpoint("models/svtr_ctc/svtr_ctc.pt")
model.eval()
```

Or load without unpickling:

```python
import json, sys
from safetensors.torch import load_file
sys.path.insert(0, "src")
from svtr_ctc.model import SVTRCTC

config = json.load(open("models/svtr_ctc/config.json"))
model = SVTRCTC.from_config(config["model"]["config"])
model.load_state_dict(load_file("models/svtr_ctc/model.safetensors"))
model.eval()
```

For CRNN-CTC, use `crnn_ctc` in the paths and `crnn_ctc.common.load_checkpoint`.

**Input.** Greyscale, with ink at 1.0 and background at 0.0. Lines are resized to the
height in `config.json` (`preprocessing.height`) with aspect ratio preserved. Vertical
lines are rotated 90° counter-clockwise, so top-to-bottom reading becomes left-to-right.
`src/crnn_ctc/data.py` implements this preprocessing, `greedy_decode` in
`src/crnn_ctc/common.py` decodes the output, and `src/*/predict.py` runs a model over a
TangutLines split.

## Training data

Both models were trained on the synthetic split of TangutLines: 13,946 training and
1,718 validation images. The images were rendered from lines of 29 Tangut works in five
typefaces, in horizontal and vertical layouts, with four degradation tiers (clean,
light, medium, heavy). See the
[dataset card](https://github.com/chiaweilinunil/paclic_2026_tangut/blob/main/dataset/dataset_card.md).

## Limitations

- The models were trained and tested on rendered text. Scores on the synthetic test
  split do not measure accuracy on manuscripts or woodblock prints.
- Output is limited to the 2,676 Tangut characters in `vocab.json`. Any other character
  is read as one of these or as unknown (`�`).
- The models need line crops as input. They do not detect or segment lines.
- Accuracy drops on heavily degraded images (CER 36.2% for CRNN-CTC, 29.4% for SVTR-CTC)
  and on the Tangut TWU typeface (20.6% and 17.1%).
- The training labels keep the modern editions' punctuation, so the models can output
  the 7 punctuation marks in `vocab.json`. Manuscripts have none; remove them from the
  output, as the evaluation does.

## Citation

```bibtex
@inproceedings{TODO,
  title     = {TODO},
  author    = {TODO},
  booktitle = {Proceedings of PACLIC 2026},
  year      = {2026}
}
```
