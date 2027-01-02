# Blind 01: did MS-100M learn to follow a changed premise?

**No reliable improvement.** With one billion training targets, the new
model picked the same answer on 949 of 1,000 pairs even though the
correct answer always changed. It solved just six pairs, far below the
designer's prediction of at least 500. It also lost the ability to give
short answers in our established reading test. Keep Boundary for that use.

[Training receipt and full results](../data/blind1b/results.json) |
[Frozen test](../evaluation/README.md) |
[Curriculum](blind-curriculum-01.md) |
[Timing](#time-and-cost)

## Unseen reasoning

A separate evaluator created eight families of rule-following problems.
We scored the existing Anchor and Boundary checkpoints and a new Blind 01
checkpoint on exactly the same items. The primary outcome was getting
**both** versions of a problem right, not just changing the answer.
The independent grader reconstructed all 2,000 answers with separate
solvers and scored anonymous predictions. Its report agreed with the
local recomputation. There were no first-place ties.

| Checkpoint and predictions | Correct / 2,000 | Changed answer / 1,000 | Both right / 1,000 |
|---|---:|---:|---:|
| [Anchor](../data/blind1b/format-anchor1b.json) | 490 (24.50%) | 19 | 2 (0.2%) |
| [Boundary](../data/blind1b/format-boundary1b.json) | 497 (24.85%) | 31 | 5 (0.5%) |
| [Blind 01](../data/blind1b/format-blind1b.json) | 506 (25.30%) | 51 | 6 (0.6%) |

Independent uniform guessing would average 25% on individual questions
and 6.25% on pairs. The second number is not a floor: these models'
choices are strongly correlated across the two versions. The new
model got both right on 3 route, 1 matching, 1 price and 1 ring pair.
It solved no heats, priority, splice or strip pairs.

Blind 01 minus Anchor was +0.4 percentage points on pairs (95% interval
-0.1 to +1.0); minus Boundary was +0.1 points (-0.5 to +0.8).
Both include zero. These are 10,000 paired bootstrap resamples within
families. They measure variation across examples, not across training
seeds, new families or different scoring procedures.

## Secondary checks

Counts correct with the existing [public reasoning](seven.md#reasoning-first)
and [reading](boundary1b.md#results) protocols. These were not blind.

| Diagnostic | Anchor | Boundary | Blind 01 |
|---|---:|---:|---:|
| FOLIO v0.0 validation / 204 | 63 | 64 | 71 |
| BBH three shuffled objects / 250 | 84 | 93 | 79 |
| BBH navigation / 250 | 145 | 145 | 105 |
| BBH Web of Lies / 250 | 127 | 128 | 120 |
| Initial premise reversed / 250 | 121 | 122 | 131 |
| Both versions correct / 250 | 0 | 0 | 1 |
| Exact short answer / 800 | 382 | 406 | 0 |
| Correct refusal on missing evidence / 224 | 72 | 44 | 0 |
| Both number edits correct / 80 | 53 | 59 | 0 |
| Local ARC-Easy / 2,365 | 865 | 815 | 765 |

The FOLIO increase still falls short of the most frequent label (72).
This ARC-Easy diagnostic is not the 2,376-item historical comparison.

We repeated the entire reading decode to investigate the zero. All 800
outputs were nonempty and 776 were distinct. Of these 800, 626 re-encoded
to 16 tokens, the generation limit. Only 38 contained an accepted answer
anywhere, and token F1 was 5.45%. The model usually continued writing
instead of extracting a short answer. A formatting problem alone is not
a convincing explanation for the low overlap. This run changed both
content and loss weighting; it cannot separate their effects.

**Next controlled test:** preserve the broad text, short answers, missing
evidence examples and loss weighting from Boundary. Replace a smaller
share of the prose with varied explanations of how a change affects a
conclusion. Use new problems from another independent evaluator, not
handpicked variants of the ones that failed here.

## Time and cost

The training loop took **177.35 seconds** (5.64 million targets/s).
GPU order to verified Q8 return took **389.70 seconds**, 89.70 seconds
over the five-minute target, compared with 424.74 for Anchor and 421.98
for Boundary. These are single launches; the difference is not a measured
kernel speedup.

| Event | Seconds since GPU order |
|---|---:|
| Verda FIN-03 Spot, eight B300s marked running | 37.35 |
| Guest reachable by SSH | 148.59 |
| First training step observed | 187.20 |
| Encrypted model ready | 365.55 |
| Download verified in local cache | 389.70 |
| Deletion requested | 391.11 |
| Instance, temporary disk and key confirmed absent | 522.05 |

With training and return unchanged, the first step would have to arrive
in about 97 seconds. The guest alone took longer than that. CPU staging
before the GPU order brings successful cold startup through return to
563.29 seconds (9:23). Including an earlier failed CPU-only upload and
restaging, elapsed time was 893.58 seconds (14:54). No GPU was rented
for that first attempt. These clocks exclude local corpus preparation
and subsequent evaluation.

The GPU estimate is $5.16 (391.11 s at $47.52/hour) plus $0.01 for both
CPU staging attempts (404.25 s at $0.096/hour). Account credit decreased
by $5.18 after cleanup, consistent with that estimate but not an itemized
invoice. We verified no instances remained and preserved the pre-existing
detached disk.

## What was blind

A designer with no prior scores wrote [the proposal](blind-curriculum-01.md).
A fresh implementation agent received only its content specification and
interface requirements. A different fresh agent wrote the evaluation
without the training recipe, benchmarks or scores, and graded model
predictions under aliases. The coordinator could see both sides.
The evaluator was frozen in `28105b6` and the complete training stream in
`6f1c489`. We drew one seed (351461405858333) after freezing the stream,
before training, rather than after training as an earlier outline had
suggested. The GPU bundle did not include this test. We did not choose
among prompts, seeds, checkpoints, subsets or grading rules based on scores.

The [protocol](../evaluation/README.md) scores two versions separately.
One premise changes and the correct answer always changes. A model
that locks onto the same answer cannot get both right. There are four
balanced choices per item. Only the actual answer text is scored, not
option letters. There is no web search, retrieval, demonstration or
tool use. The metric measures one readout of a base model, not its
ability to produce a worked solution when given extra computation.

We compared all 2,000 prompts with every training window of all three
models: no exact contiguous 32-token match. This cannot rule out shorter
matches, paraphrases or related concepts. The programs, wording, and
instances were independently written, but primitives can overlap:
the training pack has tile permutations, for example, and the evaluator
uses a different word-strip transformation task. This is not a guarantee
that all underlying algorithms are unfamiliar. These items are now public;
future improvements on this test alone are not blind evidence.

## What was trained

* Same 99,307,776 parameters, random initialization (seed 42), tokenizer,
  optimizer, schedule, 1,024 context and Q8 export as the controls.
  No upstream weights. This is a public-data research job on ordinary
  Spot GPUs, not a confidential-compute run.
* [The three phases](../data/blind1b/inputs.json) preserve the proposed
  400M / 400M / 200M target budgets and exact source allocations.
  We used the existing tested training layout instead of the designer's
  proposed new batch shape: 7,629 full updates of 131,072 targets plus one
  update of 51,712. There are 976,563 distinct nonempty training windows.
  All targets have unit weight. Anchor and Boundary instead boost selected
  answer targets, so this is a comparison of whole recipes, not an isolated
  estimate of the effect of synthetic data.
* 300M prose targets: 800,015 passages from 1,058,044 candidates using only
  the original text column of the 60 [pinned source shards](../data/distill500/sources.json).
  No teacher rewrite columns. Prioritize mechanisms, causes, definitions
  and procedures. Deduplicate by document ID and normalized opening.
  This is a style and completeness screen, not a factuality check.
* 700M generated targets: 240M executable derivations, 200M evidence,
  190M invented systems and 70M diagnosis and revision. Nineteen subtypes,
  1,897,773 complete pairs, grouped by phase. Reject repeated semantic keys
  and exact repeated token sequences. Use subset sums to hit quotas without
  splitting a generated solution. Pack the two sides in separate windows,
  fill unused tails with prose, then shuffle windows within each phase.
  Prose can span windows. The phrase marking insufficient evidence occurs
  213,452 times for 853,804 evidence texts (25.00%). Unique examples do
  not mean unique algorithms; templates recur frequently.

## Reproduction

Use the locked Mindseed environment with train and scoring dependencies.
Prepare the [Education tokenizer and cache](distill500.md#rebuild) and
the original Parquet files pinned in data/distill500/sources.json.
The generated examples are deterministic Python, not generated by an
external model. This repository does not distribute the source corpus
or weights. Follow the sources' own terms.

```bash
python scripts/fetch_distill500.py "$CACHE/distill500/source"
python scripts/screen_blind.py "$CACHE" --workers 10
python scripts/assemble_blind.py "$CACHE" select
python scripts/prepare_blind.py "$CACHE" --workers 12
python scripts/assemble_blind.py "$CACHE" pack
python -c 'import json,sys; a,b=map(open,sys.argv[1:]);sys.exit(json.load(a)!=json.load(b))' "$CACHE/blind1b/build/inputs.json" data/blind1b/inputs.json
```

Use the public benchmark option `--format-trial format-blind1b` in
scripts/public_boot.py with the pinned, preloaded ranks. For a local
reproduction of the published evaluation, set OUT to a new empty directory
and supply paths to the three local verified model receipts.

```bash
python evaluation/check_unseen.py 351461405858333 "$OUT/overlap.json" "$CACHE/blind1b/build/format-blind1b" "$CACHE/anchor1b/build/format-anchor1b" "$CACHE/boundary1b/build/format-boundary1b"
python evaluation/score_unseen.py "$CACHE" "$OUT" 351461405858333 "$BLIND" "$ANCHOR" "$BOUNDARY" --device mps
python evaluation/compare_unseen.py "$OUT/format-blind1b.json" "$OUT/format-anchor1b.json" "$OUT/format-boundary1b.json"
```
