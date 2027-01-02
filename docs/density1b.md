# Density: more explanations in the same billion tokens

[Sources](../data/density1b/sources.json) |
[Selector](../scripts/density_lessons.py) |
[Packer](../scripts/assemble_density.py) |
[Independent exam](../evaluation/transfer05.py)

## Experiment fixed before training

Can an MS-100M trained from scratch learn to respond to changed evidence by
reading a much larger share of complete explanations? Compare with
[Boundary](boundary1b.md), the parent, and [Clarity](clarity1b.md), which
changed just 28.56M positions. Keep architecture, seed, tokenizer, loss
weights, context length, optimizer and the 1,000,000,000-target budget
fixed. Do not sample checkpoints or use retrieval. One training run
cannot measure seed variance. Source, selection and volume change
together; this does not isolate one causal feature of the curriculum.

The primary outcome is **both correct** on 400 new premise-change pairs
(800 prompts). The independent author had no training text, previous
exams or scores. Seed 71245017899, ordered JSON SHA-256
`6f5dad33ae1fa9767739025c0d7a15c030fe9b8349840933f45c25e2a1753464`.
The five control prediction files were produced before the new run.
Don't use grades for data selection. Require no 32-token prompt matches.
Report individual accuracy, changed answers and the signed assignment
margin separately. A positive margin does not imply either answer was right.

Secondary outcomes: retest the preceding exam (seed 162943827501),
reading and refusal diagnostics, seven historical zero-shot benchmarks
and the existing reasoning probes. Compare against all five controls with
the same [protocol](seven.md#protocol). The [GPT-3 Small reference](https://arxiv.org/pdf/2005.14165#page=63)
is an approximate comparison, not a matched training run.
Keep full splits separate from overlap-screened splits.

## Selection

Use public train files only. [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
shards 3 through 22 supply synthetic textbook passages.
[Smol-Magpie-Ultra](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
supplies opening questions paired with their original answers. This is
selection of existing teacher text, not a new teacher inference run.
Keep source material local. The code license does not relicense datasets.

* Rank intact prose with explanations, conditions, examples, contrasts
  and definitions. Reject dangling references, incomplete passages,
  chat filler and question-bank formatting. A high score is evidence
  of explanatory structure, not proof of factual accuracy.
* Encode up to two alternatives per document. Keep at most one. Exclude
  held-out and evaluation text using the existing negative-only filters.
  Globally sort by descending integer score, breaking ties in manifest
  then source order. No repeated sampling to fill a quota.
* Reject any 15-token body match to the parent. Each 15-token span has
  a 10-token anchor at stride six. Compare the neighbors too, including
  every context of a repeated anchor. On the same pilot (the six dialogue
  files and textbook shards 3 and 5), rejecting anchors alone yielded
  24,354,524 positions, compared to 43,576,848 with exact verification.
  No pilot weights were trained. Reject every repeated 12-token phrase
  within or between new lesson bodies. Reserve uniqueness even for a
  lesson pending a length match. These checks do not detect paraphrases.
* Replace the lowest-scoring tutorial and FAQ slots first within each
  length, up to 380M positions plus at most one final slot. Allow either
  one whole lesson or two separately delimited lessons of exactly the
  combined length. No padding, truncation or weighted-target edits.
* One extra mandatory replacement removes a 337-token Boundary record
  overlapping the worker's internal loss bank (rank 7, step 1462,
  row 10, target offset 640; zero-based). Pin its original digest,
  leave the bank unchanged, exclude 10-token bank spans from new text,
  then reject any 32-token match in the finished partitions before
  provisioning. Historical worker losses on contaminated rows are
  not comparable.
* Validate the reconstructed replacement digest, position counts and
  loss mask directly from the final ranks. Publish only manifests, code
  and aggregate or item-level measurements. No remote training on
  private text. Retain the returned checkpoint only in the local cache.

## What made it into the ranks

[Input manifest](../data/density1b/inputs.json) |
[Independent audit](../data/density1b/audit.json)

7,935,317 source rows yielded 2,877,771 candidate passages (1,131,537,694
tokens including alternatives). The negative-only screen removed 436
candidates. Of the encoded candidates, 517,634 failed the parent or
internal-bank comparison, 1,257,196 failed the repetition check and
408,421 came from an already reserved row. One unmatched lesson stayed
in reserve. No repeated sampling was needed.

The 694,519 accepted lessons replaced 610,893 slots. Of 256,636,497
replacement positions, 254,810,432 came from textbooks and 1,826,065
from dialogue. This is 8.99 times the replacement volume of Clarity,
but it is predominantly one source, not a balanced mixture. 253,878,919
token IDs actually changed. All 3,423,665 weighted targets stayed fixed.
A separate reconstruction from the eight ranks recovered the exact
exchange digest. In exchanged bodies, complete nonoverlapping 16-token
blocks went from 21,428 repeat occurrences to zero (15,627,384 unique
new blocks). This is a diversity measure, not an accuracy measure.

## Reproduction

Use the dependencies, negative-only evaluation sources, source ledgers
and prepared ranks from [Clarity](clarity1b.md). Install pyahocorasick
and expose the repository's `src` and `scripts` on PYTHONPATH.
The first command caches all raw shards. To bound scratch space instead,
skip it and pass `--transient` followed by all the keys from sources.json
to the second command. This keeps the scored index and token streams
but removes temporary parquet files after successful extraction.

```bash
python scripts/fetch_density.py "$CACHE"
python scripts/prepare_density.py "$CACHE" --jobs 4
python scripts/assemble_density.py "$CACHE"
python scripts/assemble_density.py "$CACHE" --audit
python evaluation/clarity_holdout.py "$CACHE" --check format-density1b
DATA="$CACHE/science-transfer"
RANKS="$CACHE/density1b/build/format-density1b"
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/seven.json" --seven
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/reasoning.json" --reasoning
```

After validating the pins, use the isolated public-data worker with
`--format-trial format-density1b`. Time from the Spot order to a verified
local return; disclose CPU staging separately. Use local receipts and
fresh output directories. Regrading archived predictions requires no GPU.

```bash
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/fresh" "$DENSITY" "$CLARITY" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial density --device mps --assignment-margins
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/retest" "$DENSITY" "$CLARITY" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial retest04 --device mps --assignment-margins
python scripts/score_reading_billion.py "$DENSITY" "$CACHE" "$CACHE/arc-easy-4160597d.parquet" "$OUT/reading.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$DENSITY" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$DENSITY" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$DENSITY" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$DENSITY" "$OUT/scores.json" --trial density
```
