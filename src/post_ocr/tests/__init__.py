"""Offline tests for the post-OCR decoding package.

Nothing here needs a GPU, a trained checkpoint, or KenLM. The beam search is
exercised against a brute-force reference and a stub scorer, which is what makes
the search verifiable before the recogniser works.
"""
