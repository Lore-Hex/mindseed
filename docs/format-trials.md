# Format trials: six cold MS-50M builds

2026-12-29. Keep the original 12-block Format as the comparison candidate.
No variant improved complete-passage accuracy while staying within 0.5
percentage points of Format on ARC-Easy (at least 853 correct). The
[original comparison](reasoning.md#public-data-trial) still does not
establish that Format beats Extract across seeds.

Follow-up: [evidence swaps, a programmed lookup circuit and the next
curriculum experiment](induction-and-reading.md).

## Results

Six independent runs from random initialization, one at a time on Verda
FIN-03 8 x B300 Spot, public training data only. These were **not**
confidential or attested runs. Each used seed 42, 7,630 updates, exactly
1,000,000,000 valid targets and the same tokenizer. Each change starts
from Format, not the prior trial. The original Format Q8 and results were
reused, not retrained or charged again.

All returned files passed encrypted download, SHA-256, shape and cache
checks and completed a local CPU inference. The timing smoke asked for
the capital of France. None of the six supplied Paris. The reading and
science scores below are separate from that smoke.

| Run | Parameters | Both correct /400 | Answers /800 | ARC-Easy /2,365 | Web / book / Python perplexity |
|---|---:|---:|---:|---:|---|
| Format | 49,297,408 | 65 | 320 | 864 | 22.10 / 9.52 / 4.24 |
| Higher floor | 49,297,408 | 58 | 294 | 836 | 22.81 / 10.03 / 4.37 |
| Science | 49,297,408 | 55 | 295 | 842 | 22.28 / 9.64 / 4.27 |
| Grouped | 49,297,408 | 65 | 318 | 827 | 21.86 / 9.48 / 4.23 |
| Scaled norms | 49,297,408 | 50 | 288 | 858 | 22.15 / 9.60 / 4.23 |
| 10 blocks | 49,360,640 | 60 | 312 | 863 | 22.57 / 9.75 / 4.22 |
| 14 blocks | 49,234,176 | 66 | 320 | 845 | 22.62 / 9.66 / 4.26 |

The 400-passage SQuAD dev check asks two questions independently per
passage. It has no refusal points. ARC is the same fixed four-choice
subset, not a full official score. Both were graded offline from the
returned Q8; perplexities are before quantization. Grouping helped
perplexity but lost 37 ARC questions. It is not a reason to switch.

### Paired changes vs Format

Wins and losses use the preserved item order, not just the aggregate.
Two-sided exact McNemar p-values, unadjusted. These are comparisons on
reused items at one seed, not confidence intervals across training runs.

| Run | Passages won / lost | p | ARC won / lost | p |
|---|---:|---:|---:|---:|
| Higher floor | 27 / 34 | 0.443 | 153 / 181 | 0.140 |
| Science | 22 / 32 | 0.220 | 185 / 207 | 0.289 |
| Grouped | 28 / 28 | 1.000 | 155 / 192 | 0.053 |
| Scaled norms | 21 / 36 | 0.063 | 212 / 218 | 0.809 |
| 10 blocks | 30 / 35 | 0.620 | 212 / 213 | 1.000 |
| 14 blocks | 32 / 31 | 1.000 | 196 / 215 | 0.375 |

The deeper decoder's single additional complete passage came from 32
gains and 31 losses. It did not get more individual answers right.
The 10-block model traded five passages and one ARC answer for 10.34 s
less training. Confirm on independent seeds and a new article-disjoint
split before treating any accuracy change as reliable.

## End-to-end timing and spend

Seconds, one fresh Spot order per model. The GPU clock starts at the
order on a preloaded disk and ends at the first offline Mac answer, not
at the last training step. Staging, deletion and offline grading are
outside that clock. No warm second jobs. The 450 s limit was enforced
by an independent cleanup process from GPU order, with a 440 s trigger.
The operator cannot guarantee when Verda finishes deletion.

| Run | CPU prep | Rank 0 setup | Training | Order to answer | From CPU order | Delete accepted | Delete complete | USD interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Higher floor | 169.76 | 43.60 | 121.87 | 327.22 | 496.98 | 328.82 | 451.75 | 4.43221 |
| Science | 153.47 | 43.46 | 121.80 | 330.28 | 483.75 | 332.12 | 455.68 | 4.43412 |
| Grouped | 175.83 | 43.48 | 121.83 | 328.76 | 504.59 | 330.72 | 452.93 | 4.37321 |
| Scaled norms | 150.81 | 44.48 | 124.20 | 336.87 | 487.68 | 338.99 | 457.22 | 4.52907 |
| 10 blocks | 182.28 | 42.77 | 111.51 | 317.99 | 500.27 | 320.42 | 551.00 | 4.27856 |
| 14 blocks | 213.73 | 43.54 | 134.06 | 333.94 | 547.67 | 335.70 | 565.24 | 4.49782 |

- All six delivered before 450 s from GPU order; none beat 300 s.
  The historical Format took 330.20 s, including 121.85 s training,
  on a different boot profile (64 vs 32 online CPUs). Do not attribute
  cold-time differences solely to the model.
- None met 450 s from a fresh **CPU** order. The table uses the successful
  stage for 14 blocks. The first CPU upload timed out before any GPU order.
  That setup was deleted; retrying with four transfers over an existing
  SSH connection worked. Including that first attempt and the retry gap,
  the last job took 818.79 s from the initial staging order. No GPU run
  was repeated. Corpus preparation is not included.
- Delete columns are seconds from GPU order using Verda journal events.
  All delete requests were accepted by 339 s. All final deletion events
  were later than 450 s. All trial instances, disks and operator keys
  were verified absent, including the failed CPU attempt. The existing
  detached disk was not modified.
- **Net observed project spend: $26.54499.** Account credit decrease
  plus the single automatic replenishment. USD rows are observed changes
  between balance samples adjusted for the replenishment, not itemized
  invoices. Boundaries were the GPU preflights for the first five runs,
  the first 14-block staging preflight and the final balance. A sample
  can include neighboring CPU staging, storage, and delayed usage/refunds.
  Rates at order were $48/h GPU and $0.096/h CPU. Verda describes its
  [prepayment and refund timing](https://docs.verda.com/account/billing/pricing-and-billing/).

The fastest run spent 206.48 s outside its 111.51 s training loop. At
unchanged throughput, saving over 18 s of startup or transfer would put
that run under five minutes. For the original Format, budget over 30 s
of savings. Avoid switching training data just to optimize cold start.

## Reproduction notes

See the [research plan](ms50m-research.md) and the
[public data builder](../scripts/prepare_format_trials.py). The floor
experiment ran revision `52f79744d`, all subsequent experiments
`f6310699e`. Run one public boot job at a time with
`scripts/public_boot.py --format-trial NAME` in the existing isolated
public worker service with its matching pinned rank directory and a
fresh recipient. This is not a general-purpose hosted profile.

| Name | Only change vs Format |
|---|---|
| `format-floor` | End cosine at 30% instead of 10% of 0.0006 peak. |
| `format-science` | Replace 40M web targets with explanatory science and math sections. |
| `format-group` | Permute complete examples within stages into adjacent, equal-length slots. |
| `format-scale` | Scale each pre-attention and pre-MLP norm output by the inverse square root of block index, then verify and fold gains before Q8. |
| `format-10` | 10 blocks, FFN 1,984 instead of 12 blocks, FFN 1,536. |
| `format-14` | 14 blocks, FFN 1,216. |

The science selection was rule-filtered, not individually reviewed.
It used 74,172 sections, one pass: 23,867,626 Pressbooks targets,
923,826 OER Commons and 15,208,548 LibreTexts. The initial filter fell
4,469,902 targets short. Additional science topics and explanation
patterns plus LibreTexts as a third archive let us hit the budget without
repetition. Rejected 39 holdout overlaps. Source archives are pinned
in the builder. Keep their provenance local; no redistribution clearance
is implied. Grouping assigned 31,437 adjacent pairs with distinct answers.
Both builds kept all 3,139,581 weighted labels and the five-stage schedule.

To rebuild the two changed datasets with the same inputs as the
[Format preparation](reasoning.md#public-data-trial), provide the three
pinned Common Pile archives in one directory. Use the original Format
rank directory, books-only classroom pack, Extract overlay directory,
SQuAD dev JSON and ARC-Easy test parquet. The environment needs the
training and curation extras plus pyahocorasick.

```sh
python scripts/prepare_format_trials.py science "$FORMAT_RANKS" "$BOOKS" "$QA" "$OUT/format-science" "$ARCHIVES" "$DEV" "$ARC"
python scripts/prepare_format_trials.py group "$FORMAT_RANKS" "$BOOKS" "$QA" "$OUT/format-group" "$ARCHIVES" "$DEV" "$ARC"
```

For the other four jobs reuse the verified Format rank bytes. Verify each
receipt's recipe, public root, kernel digests, target and parameter counts.
Use [load_q8](../scripts/score_classroom.py) with the dimensions from
[trial_shape](../scripts/bench_8gpu.py), then the same
[paired_check](../scripts/reader_exam.py) with holdout enabled and
ARC test mode with Metal. Never load a prior model as initialization.

## Induction and curriculum

Two more public, non-attested MS-50M trials, each starting from scratch.
Compare each to the original 12-block Format, not to each other. Both
use seed 42, 49,297,408 parameters, 7,630 steps, 1B valid targets, the
same 3,139,581 specially weighted labels and the same optimizer schedule.

- **format-induction** (`6d0b524`): exactly the Format token stream.
  Seed one previous-token head and one matching head, using a constant
  anchor and two small feature ranges. QK norm gains in the first block
  are shared across heads. No frozen parameters, output replacement,
  inference changes or prior weights. This tests the soft initialization
  as a whole, not the effect of each change in isolation.
- **format-contrast** (`348824f`): unchanged random initialization.
  Replace 48,035,139 web targets in previously unused full web slots.
  First 105,175 pairs (19,999,998 targets) ask about reassigned items,
  routes, revisions and reverse lookup. Then 52,351 pairs (28,035,141
  targets) swap which reader is asking which question about an unchanged
  SQuAD training passage. Twins are never packed in the same window.
  These added answers have normal loss weight. Existing reading examples
  keep their original 32x answer weight. The unused 6,964,861 targets
  under the 55M cap retain their web text. This replaces one part of
  Format, not the entire [suggested curriculum](induction-and-reading.md).

The contrast builder excludes additions matching the existing normalized
SQuAD dev / ARC-Easy test filter. This is not a guarantee against
paraphrases. It does not alter the original corpus. A second independent
build matched the pinned digest of all eight rank-file hashes. Uses
the existing curation dependencies plus pyahocorasick 2.2.0.

```sh
python scripts/prepare_contrast.py "$FORMAT_RANKS" "$BOOKS" "$QA" "$OUT/format-contrast" "$SQUAD_TRAIN" "$DEV" "$ARC"
```

Run each through the public trial launcher with its pinned rank directory.
The [attention probe](../scripts/weight_program.py) also works on either
returned cache ID via `--build-id "$BUILD_ID" --reference-only`.

### What transferred?

These are [full-answer evidence swaps](../scripts/weight_program.py).
Each cell is individual correct answers / pairs with **both** versions
correct, not a fraction. Ownership and location have 128 answers in 64
pairs each. Transfer has 256 answers in 128 pairs: a play, a timeline,
connecting passengers to landing cities, and linking interviews to occupations.
These four new templates were written after the curricula were fixed.
All are diagnostics; these are not standard benchmark scores.

| Q8 | Ownership | Location | Transfer | ARC-Easy validation (567) |
|---|---:|---:|---:|---:|
| Format | 70 / 15 | 0 / 0 | 7 / 0 | 207 |
| Induction | 75 / 22 | 39 / 2 | 3 / 0 | 213 |
| Contrast | 76 / 19 | 43 / 3 | 9 / 2 | 196 |

The improvement from 0 to 43 individual location answers looks much
less encouraging when only three stories survive both assignments.
The separate validation split, scored with the same llama.cpp binary,
gained 61 answers and lost 55 for induction (p=0.643); contrast gained
47 and lost 58 (p=0.329). Both are compared to Format.

### Time to first answer

Seconds on Verda FIN-03 8 x B300 Spot. The USB-user proxy here is a
verified encrypted return, local Q8 cache readback and a CPU completion
on the Mac. Both missed the Paris question. No private data was used.

| Trial | CPU prep | Rank 0 setup | Training | GPU order to local | CPU order to local |
|---|---:|---:|---:|---:|---:|
| Induction | 220.78 | 44.01 | 121.84 | 337.12 | 557.91 |
| Contrast | 534.44 | 44.12 | 121.94 | 322.27 | 856.71 |

Neither beat 300 s. Both met 450 s **from GPU order**, neither from
an empty CPU staging environment. CPU prep includes transfer and boot
disk staging but excludes local dataset creation. The 14.86 s difference
between runs was not a training speedup. Do not infer anything about
attested boot performance from these ordinary Spot runs.

### End results

Same local Q8 scoring protocol and saved question order as the six earlier
runs. The test set is the four-option subset of ARC-Easy. Perplexities are
from the models before Q8 export.

| Run | Both /400 | Answers /800 | ARC /2,365 | Web / book / Python perplexity |
|---|---:|---:|---:|---|
| Format | 65 | 320 | 864 | 22.10 / 9.52 / 4.24 |
| Induction | 63 | 322 | 892 | 21.84 / 9.41 / 4.20 |
| Contrast | 54 | 300 | 821 | 23.03 / 9.85 / 4.27 |

Paired comparisons against Format (wins / losses, unadjusted two-sided
exact McNemar p):

| Trial | Both | p | ARC | p |
|---|---:|---:|---:|---:|
| Induction | 34 / 36 | 0.905 | 210 / 182 | 0.173 |
| Contrast | 26 / 37 | 0.207 | 182 / 225 | 0.037 |

**Keep Format.** Neither reached the 77-passage screen. The induction
prior is worth replicating, particularly for science, but the extra 28
ARC answers are inconclusive. Contrast regressed on both principal
measures. Do not infer a causal effect of pairing alone: a matched
single-world control was not run. Do not generalize to the proposed
full 80M/740M/180M rewrite, which was not tested.

Verda accepted GPU deletion at 338.59 s and 323.70 s, and recorded final
deletion at 457.60 s and 448.27 s respectively. Both temporary CPU and
GPU machines, disks and operator keys were verified gone; the original
detached disk was preserved. At $48/hour the order-to-delete-request
estimate is $4.51 + $4.32 = $8.83 for GPUs, excluding staging and storage.
The project balance rose by $11.13945 across the two runs, consistent
with a $20 replenishment and $8.86 net spend, but the replenishment
amount was not independently verified. These are not itemized charges.
