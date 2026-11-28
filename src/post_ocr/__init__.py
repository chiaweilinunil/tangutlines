"""Language-model-assisted CTC decoding for the TangutOCR baselines.

The OCR network is never retrained. A trained CTC checkpoint is run once per
split to cache its per-frame output distribution, and every decoder experiment
then reads that cache instead of the GPU:

    dump_logits  ->  <split>.npz  ->  decode / tune / oracle

Three decoding conditions are compared, all on identical network weights:

    greedy                    argmax, collapse repeats, drop blank
    prefix beam search        beam over the CTC lattice, no linguistic prior
    prefix beam search + LM   the same search scored with a character n-gram LM

Separating the middle condition from the last is the point: it distinguishes a
gain from better *search* from a gain from Tangut *sequence statistics*.
"""

from __future__ import annotations

__all__ = ["cache", "beam", "lm"]
