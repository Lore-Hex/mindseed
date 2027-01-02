# Clarity: does less repetitive teacher text transfer?

[Manifest](../data/clarity1b/inputs.json) |
[File audit](../data/clarity1b/audit.json) |
[Selection](../scripts/clarity_lessons.py) |
[Packer](../scripts/assemble_clarity.py) |
[Blind test](../evaluation/transfer04.py)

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
