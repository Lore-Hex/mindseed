# Density: more explanations in the same billion tokens

[Sources](../data/density1b/sources.json) |
[Selector](../scripts/density_lessons.py) |
[Packer](../scripts/assemble_density.py) |
[Independent exam](../evaluation/transfer05.py)

**Result: better at predicting missing words, worse at using evidence.**
Density was below the historical GPT-3 Small reference on all seven tasks.
It did not improve the primary outcome. Keep Boundary and Clarity for
reading comparisons. Do not replace them with this model.

[Training receipt and grades](../data/density1b/results.json) |
[New exam](../data/density1b/fresh.json) |
[Retest](../data/density1b/retest.json) |
[Overlap](../data/density1b/overlap.json) |
[Common validation rows](../data/density1b/holdout.json)

## Independent reasoning

| Model | Correct /800 | Both /400 | Changed answer /400 | Right shift /400 | Prior exam both /400 |
|---|---:|---:|---:|---:|---:|
| Anchor | 192 | 1 | 9 | 192 | 5 |
| Boundary | 189 | 1 | 19 | 204 | 6 |
| Focus | 200 | 1 | 10 | 167 | 3 |
| Reason | 202 | 1 | 24 | 208 | 9 |
| Clarity | 184 | 2 | 19 | 193 | 12 |
| Density | 193 | 2 | 17 | 209 | 2 |

One decisive fact changed in each pair. Density gave the same answer
383 times out of 400 despite the correct answer always changing.
Individual accuracy (24.1%) was near the 25% uniform-guess baseline.
A model making independent uniform guesses would average 25 complete
pairs; this model's choices are highly correlated. Density and Clarity
each solved two pairs but none in common. The paired 95% bootstrap
interval for the difference was -1 to +1 percentage points. On the
older test Density lost 2.5 points versus Clarity (interval -4.25 to
-0.75) and changed answers only 7 times. Intervals measure item, not
training-seed, variation. The older controls are the archived vectors.

## Evidence and reading

| Task | Anchor | Boundary | Clarity | Density |
|---|---:|---:|---:|---:|
| Exact answers /800 | 382 | 406 | 401 | 362 |
| Both questions /400 | 97 | 109 | 110 | 84 |
| Correct refusals /224 | 72 | 44 | 58 | 47 |
| False refusals /800 | 67 | 60 | 53 | 63 |
| Both number edits /80 | 53 | 59 | 56 | 60 |

Reading token F1 fell from 60.38% to 56.23%. Number edits improved
slightly, but Density gained 29 and lost 55 complete reading pairs
versus Clarity. FOLIO: 60/204, navigation: 145/250, shuffled objects:
83/250. It got 129/250 Web of Lies questions right, 119/250 on their
flipped versions and **zero** right on both. It scored 516/1,436
on RACE-M versus 500 without the question and 370 without the article.
Restoring the question gained 88 answers and lost 72.

## Historical comparison

Full split percent correct. Only the last column uses a common screened
subset; there is no screened GPT-3 reference. The scans found three
additional short stems relative to the control union (one OpenBookQA,
two PIQA), no new long matches and no reasoning probe matches. The
screen cannot exclude paraphrases. All 110 CPU rechecks agreed with Metal.

| Task | Anchor | Boundary | Focus | Reason | Clarity | Density | GPT-3 Small | Density screened |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| arc-easy | 38.22 | 36.32 | 38.43 | 35.52 | 37.88 | 36.24 | 43.6 | 861/2376 |
| openbookqa | 31.60 | 31.60 | 32.80 | 30.20 | 31.60 | 32.40 | 35.6 | 150/470 |
| piqa | 58.60 | 57.40 | 56.69 | 55.98 | 57.40 | 58.05 | 64.6 | 934/1605 |
| lambada | 18.28 | 18.13 | 19.12 | 19.12 | 19.23 | 21.44 | 42.7 | 1105/5153 |
| hellaswag | 28.25 | 28.12 | 28.23 | 27.95 | 28.07 | 28.16 | 33.7 | 2828/10042 |
| race-m | 39.14 | 38.72 | 37.26 | 37.81 | 38.23 | 35.93 | 42.1 | 516/1431 |
| race-h | 30.76 | 30.79 | 30.39 | 29.87 | 30.96 | 31.28 | 35.2 | 1090/3484 |

The biggest gain over Clarity was LAMBADA: 370 new successes and
256 losses, a net 114/5,153. The closest historical gap was 3.2
points on OpenBookQA. The ARC diagnostic in the reading suite uses
a different split; the historical comparison uses 2,376 items.

On the same 21 clean validation rows, loss on textbook prose improved
from 2.471 to 2.367 versus Clarity, but web prose worsened from 3.243
to 3.287 and Python from 3.329 to 3.553. These tiny samples are
consistent with specialization. They do not prove that more explanation
tokens are generally harmful. A better follow-up would hold topic and
length fixed, and compare explanatory prose with independently checked
worked examples where changing one condition changes the consequence.
Use new sources and a fresh independent test, not these questions.

## Timing and cost

Trained once from random initialization (99,307,776 parameters, seed 42)
on eight non-confidential B300s, Verda FIN-03 Spot, public text only.
The environment was not attested. Timing from the GPU order: running
46.6s, reachable 158.5s, first step observed 197.8s, last step 372.1s,
encrypted checkpoint 376.9s, verified local Q8 return **398.7s**.
Training itself took 177.3s (5.64M targets/s). Return was 18.9s faster
than Clarity but 98.7s over the five-minute goal. The prior CPU stage
added 199.2s, for 597.8s from CPU order. This excludes offline corpus
preparation and evaluation.

Deletion was requested 400.4s after the GPU order; teardown was confirmed
at 530.6s. The staging VM, GPU VM, temporary volume and temporary SSH key
were gone. Estimated compute was $5.29 using order-to-deletion-request
intervals and confirmed rates of $47.52/hr GPU node and $0.096/hr CPU.
This is not an invoice. The account balance rose during the run, so
a balance difference cannot identify the actual charge.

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
python evaluation/clarity_holdout.py "$CACHE" --include-density --output "$OUT/holdout.json"
```
