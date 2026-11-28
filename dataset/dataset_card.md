# TangutLines

Tangut line images paired with Unicode ground truth: a synthetic set rendered
from a digital corpus, and a small real set cropped from manuscript photographs.

```
dataset/
  synthetic/
    build_config.json              every build parameter, plus SHA-256 of each
                                   corpus file, font, and source module
    charset.tsv                    every Tangut codepoint (7,059): corpus count
                                   and number of typefaces that render it
    lines.jsonl                    the 8,612 source lines
    images/{train,val,test}/
      metadata.jsonl               one record per image: the labels
      {horizontal,vertical}/*.png
  real/
    {妙法蓮華經,維摩詰經}/
      lines.jsonl                  transcriptions
      images/*.png                 one crop per manuscript column
```

## Synthetic

23,464 images from 8,612 lines across 29 works: 111,463 Tangut characters over
2,809 distinct Tangut characters, plus 4,407 punctuation marks over 7 types.
Lines are 4–18 Tangut characters long, mean 12.9, not counting punctuation
(4–24, mean 13.5, with it).

| split | images | lines | renders per line |
|---|---:|---:|---:|
| train | 13,946 | 6,973 | 2 |
| val | 1,718 | 859 | 2 |
| test | 7,800 | 780 | 10 |

Train and validation lines get one typeface and one degradation tier per line,
shared by both layouts. The typeface is sampled uniformly among those that
render every character of the line; the tier is sampled with weights
clean 40%, light 25%, medium 20%, heavy 15%. Test lines are rendered in all
five typefaces and both layouts at a single tier per line, with tiers balanced
at 195 lines each, so per-typeface and per-layout comparisons are paired by
`line_id`. Layouts are exactly balanced, 11,732 images each; tiers and
typefaces are not, because train and validation tiers are sampled by weight and
a typeface is only used for lines it can fully render.

| tier | images | | typeface | images |
|---|---:|---|---|---:|
| clean | 8,214 | | Noto Serif Tangut | 4,874 |
| light | 5,949 | | Tangut N4694 | 4,864 |
| medium | 5,006 | | new Tangut Std | 4,804 |
| heavy | 4,295 | | Tangut Mojikyo | 4,690 |
| | | | Tangut TWU | 4,232 |

**Splits are random within documents**, so train and test share vocabulary and
register. Results on this test split measure recognition, not generalisation to
an unseen work. Duplicate lines are removed before splitting: several editions
repeat formulaic Buddhist phrasing verbatim, which would otherwise put identical
strings on both sides of the split.

**The test split contains no character that any typeface lacks.** Lines are
assigned 80:10:10 before rendering. Pairing needs every test line to render in
all five typefaces, so the 100 test lines containing a character missing from
at least one typeface were then dropped: 8,712 candidate lines, 8,612 rendered.
This filter applies to the test split only. 982 train and validation lines
(885 train, 97 val) contain such characters and are kept, rendered in a
typeface that covers them. The 69 characters with incomplete typeface coverage
(`n_fonts` < 5 in `charset.tsv`, 1,181 occurrences) therefore appear in train
and validation but never in test, and the realised split is 6,973 / 859 / 780
lines (81 / 10 / 9%).

`metadata.jsonl` fields: `file_name`, `sample_id`, `split`, `line_id`, `doc`,
`source_line`, `text`, `lfw`, `codepoints`, `layout`, `font`, `tier`,
`n_chars`. `text` is the OCR target; `lfw` gives Li Fanwen catalogue numbers
and `codepoints` an ASCII-safe form of the same string. `n_chars` counts
Tangut characters only, so it is shorter than `text` on the 2,534 lines that
contain punctuation.

The build is deterministic given `seed = 20260805`. The builder in
`src/build_dataset/` now removes punctuation by default; run it with
`--keep-punctuation` to reproduce this release's lines exactly. Because of that
change, the hashes of `corpus.py` and `build_dataset.py` in `build_config.json`
identify the builder version used for this release, not the current files.

## Real

1,132 crops from two manuscripts, of which 607 carry a transcription. Every crop
is a vertical column read top to bottom.

| document | images | transcribed | characters |
|---|---:|---:|---:|
| 妙法蓮華經 | 575 | 50 | 761 |
| 維摩詰經 | 557 | 557 | 9,149 |

`lines.jsonl` fields: `file_name`, `line_id`, `doc`, `source_line`, `text`,
`n_chars`. `source_line` numbers columns within each manuscript's own
transcription and does not index the synthetic corpus.
