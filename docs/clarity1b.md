# Clarity: does less repetitive teacher text transfer?

[Manifest](../data/clarity1b/inputs.json) |
[File audit](../data/clarity1b/audit.json) |
[Selection](../scripts/clarity_lessons.py) |
[Packer](../scripts/assemble_clarity.py) |
[Blind test](../evaluation/transfer04.py)

**Clarity recovered most of the reading performance lost in Reason,
but did not establish general reasoning.** It solved 12/400 new pairs
versus Boundary's 6, yet it solved only 1/400 on the previous test.
Changing 2.86% of the corpus was not enough to beat the historical
GPT-3 Small scores. Keep Boundary as the reading control.

[Training receipt and scores](../data/clarity1b/results.json) |
[New exam](../data/clarity1b/fresh.json) |
[Retest](../data/clarity1b/retest.json) |
[Screened loss](../data/clarity1b/holdout.json) |
[Overlap flags](../data/clarity1b/overlap.json)

## Independent reasoning

| Model | Single answers /800 | Both /400 | Changed answer /400 | Right shift /400 | Prior exam both /400 |
|---|---:|---:|---:|---:|---:|
| Anchor | 296 | 5 | 21 | 202 | 1 |
| Boundary | 307 | 6 | 35 | 204 | 1 |
| Focus | 274 | 3 | 34 | 207 | 0 |
| Reason | 296 | 9 | 23 | 204 | 2 |
| Clarity | 303 | 12 | 49 | 205 | 1 |

Every pair has four choices. Only one decisive fact changes and the
correct answer must change. Clarity changed its answer on just 49 pairs.
A right shift means the relative log likelihood of the new correct
answer increased against the previously correct one. The model need not
pick either answer to get this diagnostic right. Direction was close
to a coin flip. Independent uniform guesses would solve 25/400 pairs
in expectation; the model's guesses on similar inputs are not independent.

The new 12 successes were 7 grouping problems, 2 using plans, 2 tracking
belongings and 1 matching requirements. Boundary solved 4, 2, 0 and 0.
One success was common to both. The difference was +1.5 percentage points
with a family-stratified paired 95% bootstrap interval of -0.5 to +3.5
points. This is variation over items, not runs. The independent evaluator
regraded all five anonymized vectors and reproduced every overall and
per-family count. All five scored without exact 32-token prompt hits.
The prior-exam controls are the archived predictions and margins from
Reason. Clarity scored 196/800 individual questions on that exam.

## Reading and abstention

| Task | Anchor | Boundary | Focus | Reason | Clarity |
|---|---:|---:|---:|---:|---:|
| Exact answers /800 | 382 | 406 | 381 | 335 | 401 |
| Both questions /400 | 97 | 109 | 96 | 81 | 110 |
| Correct refusals /224 | 72 | 44 | 53 | 64 | 58 |
| Incorrect refusals /800 | 67 | 60 | 67 | 70 | 53 |
| Both number edits /80 | 53 | 59 | 58 | 55 | 56 |

Token F1 was 60.38%. The refusal tests are separate from the new premise
pairs. Neither more abstention nor greater willingness to answer alone
explains the result: Clarity refused more unsupported questions and
fewer answerable ones than Boundary.

## Historical reference

Percent correct on the full published splits. The [Table H.1
reference](https://arxiv.org/pdf/2005.14165#page=63) is GPT-3 Small
zero-shot. The local [protocol](seven.md#protocol) approximates it.
The final column excludes the union of flags across all five runs;
there is no corresponding filtered reference.

| Task | N | Anchor | Boundary | Focus | Reason | Clarity | GPT-3 Small | Clarity screened |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| arc-easy | 2376 | 38.22 | 36.32 | 38.43 | 35.52 | 37.88 | 43.6 | 900/2376 |
| openbookqa | 500 | 31.60 | 31.60 | 32.80 | 30.20 | 31.60 | 35.6 | 146/471 |
| piqa | 1838 | 58.60 | 57.40 | 56.69 | 55.98 | 57.40 | 64.6 | 930/1607 |
| lambada | 5153 | 18.28 | 18.13 | 19.12 | 19.12 | 19.23 | 42.7 | 991/5153 |
| hellaswag | 10042 | 28.25 | 28.12 | 28.23 | 27.95 | 28.07 | 33.7 | 2819/10042 |
| race-m | 1436 | 39.14 | 38.72 | 37.26 | 37.81 | 38.23 | 42.1 | 549/1431 |
| race-h | 3498 | 30.76 | 30.79 | 30.39 | 29.87 | 30.96 | 35.2 | 1081/3484 |

Clarity scored higher on all seven than Reason. Against its actual parent
Boundary, it gained on ARC-Easy, LAMBADA and RACE-H, tied OpenBookQA and
PIQA, and lost on HellaSwag and RACE-M. The closest GPT-3 Small gap was
3.87 percentage points on RACE-M. All 110 CPU checks agreed with Metal.
The 2,365-item reading ARC diagnostic is not the 2,376-item historical test.

Clarity got 539/1,436 RACE-M questions right with only the article.
Restoring the question gained 86 answers and lost 76. Keeping only the
question got 390. On distinguishing genuine reasoning from plausible
continuations, Clarity still has a long way to go: FOLIO 65/204,
navigation 145/250, shuffled objects 85/250, and both versions of
Web of Lies correct on just 1/250 pairs.

We screened all new passages separately, then all packed ranks. No
new benchmark items were flagged relative to the Anchor/Boundary
union. The seven-task scan included 4 RACE-H items sharing an
article and short stems. No long questions or reasoning probes matched.
This does not rule out source or paraphrase overlap.

## Internal loss audit

The standard worker's 24 held-out sequences are **not clean**.
Every model's training data shared at least 32 consecutive tokens with
FineWeb row 3. Clarity also matched Cosmopedia rows 3 and 7. The latter
source is also used for our teacher text. Overlap is not necessarily
a copy of a whole sample. Do not use the raw before/after bank loss in
the training receipt to compare models.

[Offline check](../evaluation/clarity_holdout.py): remove the union of
these three rows from every model and recompute mean next-token
cross entropy in nats on the verified Q8 checkpoints on CPU. Lower
is better. These are tiny, post-hoc diagnostics, not effectiveness tests.

| Model | FineWeb (7) | Cosmopedia (6) | Python (8) |
|---|---:|---:|---:|
| Anchor | 3.252 | 2.569 | 3.361 |
| Boundary | 3.250 | 2.584 | 3.387 |
| Focus | 3.246 | 2.580 | 3.379 |
| Reason | 3.332 | 2.678 | 3.439 |
| Clarity | 3.243 | 2.471 | 3.329 |

Use the new preflight command before future billion-token runs.
It rejects this historical mix as expected. To keep a meaningful
holdout, reselect mismatched documents before the next training job,
including the inherited FineWeb material, or freeze a disjoint bank.

```bash
python evaluation/clarity_holdout.py "$CACHE" --check format-clarity1b
```

To reproduce the corrected measurements without launching a job:

```bash
python evaluation/clarity_holdout.py "$CACHE" --output "$OUT/holdout.json"
```

## Runtime

One public-data, non-attested Verda Spot 8x B300 job in FIN-03.
No second launch. All times from the GPU order unless indicated.

| Event | Seconds |
|---|---:|
| CPU order to GPU order (additional) | 228.49 |
| GPU instance running | 39.47 |
| Guest reachable | 152.42 |
| First observed update | 191.78 |
| Last observed update | 368.07 |
| Encrypted checkpoint ready | 371.65 |
| Verified return on Mac | **417.58** |
| GPU deletion requested | 418.83 |
| Cleanup confirmed | 545.96 |

Training alone took 177.29 seconds. The five-minute target was missed
by 117.58 seconds with a preloaded disk. The encrypted return took
45.92 seconds. A 177-second loop leaves just 123 seconds for *all*
other steps. The provider's running state did not mean the guest was
ready to train. Even instant download alone would not meet the target.

Total staging request to verified return was **646.06 seconds**. This
excludes offline preparation and evaluation. The account balance dropped
by **$5.54**, consistent with $47.52/hour GPU and $0.096/hour CPU
plus storage. This is a balance change, not a line-item bill. The
staging VM, GPU VM, trial disk and temporary SSH key were removed;
the older detached disk was not touched.

## Frozen comparison

Start from the [Boundary](boundary1b.md) **curriculum**, not its weights.
Train MS-100M from random initialization (99,307,776 parameters, seed
42, one billion next-token targets, same optimizer, 1,024-token context
and 7,630 updates). Change only unweighted, whole tutorial and FAQ
records. No new prompts, teacher calls, retrieval or fine-tuning.
This is selection from existing text distillation, not a new teacher run.

| Source | Candidate passages | Kept | Targets |
|---|---:|---:|---:|
| Cosmopedia v2 | 973,395 | 88,094 | 25,409,124 |
| Orca-Math | 119,042 | 13,022 | 3,153,209 |
| Unchanged slots | | | 971,437,667 |
| Total | | | 1,000,000,000 |

A fresh author without benchmark access wrote the prose and math filters.
A separate evaluator without access to the curriculum wrote 400 new pairs
and solved them independently from the rendered text. Primary outcome:
both answers correct when a premise changes. Use the frozen
[scoring rule](../evaluation/unseen_rules.py), seed 162943827501 and
ordered record digest
`e6423c58f4d393e650e782956694e00e44e0e06624d280323f1226c8ac872dec`.
Also measure whether the log odds move toward the new answer, a weaker
diagnostic that uses the answer keys only after prediction. Compare
Anchor, Boundary, Focus, Reason and Clarity on this same exam. Retest
the [Reason](reason1b.md) exam, reading diagnostics, and [historical
comparison](seven.md) as secondary checks. Do not select a checkpoint
on these results. One training seed cannot measure run-to-run variance.

## Selection and audit

* [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
  includes Mixtral-generated textbooks and other prose. Rank intact,
  contiguous paragraphs by signs of explanation, cause, example,
  readability and self-containment. Up to four candidates per document,
  at most one accepted. Use the first shard pinned in
  [sources.json](../data/sources.json), not the whole collection.
* [Orca-Math](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k)
  contains GPT-4 Turbo worked solutions. Keep the question and complete
  solution. Filter broken wording and unresolved problems. Check isolated
  arithmetic statements and some conclusions; this does not verify every
  step or establish that the answer solves the word problem.
* Use the [Focus](focus1b.md) source scores to select weaker slots
  in Boundary, worst first within each length. Require the same encoded
  length, including BOS and EOS, with no truncation. Skip held-out text.
  Ceilings of 30M math and 80M prose are not quotas. Reject substantial
  phrase overlap even if this leaves slots unchanged.
* Index every sixth 10-token block of the original rank streams,
  including masked values after stripping the weights. Check **every**
  start in a candidate. Thus any 15-token match within one parent
  window is caught, as are some shorter matches. Reject any 12-token
  span repeated within or between selected bodies. These checks do
  not rule out paraphrases, mistakes or topic overlap.
* An independent pass over the eight output partitions recovered the
  exchange digest. 28,171,062 token IDs actually differed in 28,562,333
  replaced positions. All 3,423,665 weighted targets and their positions
  were preserved. The exchanged bodies contained 1,725,275 complete
  nonoverlapping 16-token blocks, all distinct (2,737 repeat occurrences
  in the original slots). This measures only replaced text, not the
  whole billion. [Reason](reason1b.md) had 26.22% repetition on its
  changed material, but also changed much more text on a different parent.

## Reproduce

Use the same local dependencies, pre-tokenized [Boundary](boundary1b.md)
partitions, [Focus](focus1b.md) candidate screen and source ledger,
and benchmark sources. Install pyahocorasick in the training environment.
Place the pinned files at `$CACHE/cosmopedia-v2.parquet` and
`$CACHE/clarity1b/orca.parquet`. The second is
[train-00000-of-00001.parquet](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/resolve/29255d1770cc4eac66e5e7fa378cba542c026350/data/train-00000-of-00001.parquet).
Both hashes are checked. Keep upstream data and all checkpoints local;
Apache-2.0 covers the code, not the datasets.

```bash
python scripts/assemble_clarity.py "$CACHE"
python scripts/assemble_clarity.py "$CACHE" --audit
DATA="$CACHE/science-transfer"
RANKS="$CACHE/clarity1b/build/format-clarity1b"
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/seven.json" --seven
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/reasoning.json" --reasoning
```

Run the isolated public research worker with
`--format-trial format-clarity1b` and the pinned ranks. For scoring
use the five local receipt paths in the order shown. Use fresh output
directories. The operator scripts that order compute are not required
to regrade the published answers.

```bash
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/fresh" "$CLARITY" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial clarity --device mps --assignment-margins
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/retest" "$CLARITY" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial retest --device mps --assignment-margins
python scripts/score_reading_billion.py "$CLARITY" "$CACHE" "$CACHE/arc-easy-4160597d.parquet" "$OUT/reading.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$CLARITY" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$CLARITY" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$CLARITY" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$CLARITY" "$OUT/scores.json" --trial clarity
```
