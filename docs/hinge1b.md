# Hinge: what changes the answer?

[Manifest](../data/hinge1b/inputs.json) | [Rank audit](../data/hinge1b/audit.json) |
[Quantitative generator](../scripts/hinge_numbers.py) |
[Causal generator](../scripts/hinge_causes.py) |
[Selection](../scripts/assemble_hinge.py) |
[Independent test](../evaluation/transfer06.py)

## Hypothesis fixed before training

Does a small amount of worked counterfactual text help a model use
changed evidence without becoming sensitive to irrelevant details?
Neon initially suggested 80M tokens. When the pilot showed frequent
template reuse, it recommended an **8M ceiling**, holding out one
family per domain, rejecting repeated wording and stopping short of
the cap as needed. This is an original programmatically generated
pilot, not model paraphrases of external textbooks.

Use Boundary's seed, optimizer, tokenizer, architecture, loss weights
and 1B targets. Train from scratch once, using only public or original
text. Order at most one non-confidential Spot node. No checkpoint
selection, online lookups or private data. Compare the final verified
Q8 return against the six prior checkpoints on the same exams.

Primary outcome: both answers correct on 400 blind premise-change
pairs. A flip alone is not a success. Check a matched 400 pairs where
the edit should *not* change the answer. Record individual accuracy,
unnecessary flips, prior-exam performance, reading, seven historical
[GPT-3 Small comparisons](seven.md), and common clean validation loss.
Require both-correct gains over Boundary and improved exact revision
answers on the two unseen generator families to claim useful transfer.
Also check Neon's original targets: reading at least 416/800, changed
answers up at least five points, irrelevant flips at most 15%, LAMBADA
at least 18.7%. A single seed cannot establish a durable effect.

The evaluator worked separately without training data or model scores.
Both fresh exams use seed 72460231353. Canonical digests before training:

- Changed: `eeb1227068196d6bf8bfeead63f3dd4d55743b9eea5762639556d7187aedd553`
- Invariant: `8efdd97531bf3736e78a345be672bff9c5964000f7541e5e220f8f09d4239712`
- No-choice scenarios: `1fb8154a8fb7088d62829f035030916a1ae59f318343126eba414b5d7e363567`

## What changed

* Generate a setup and direct answer, show the reasoning, change one
  input, then state and explain the revised answer. Use local rules and
  recompute the outcomes. These are solver checks, not a guarantee
  that every rendering is unambiguous to a reader.
* Screen 81,920 candidates per generator. Exclude booking windows and
  layered mechanisms entirely. Favor low-reuse examples within each
  deterministic batch. In each remaining family admit three changed
  outcomes per unchanged outcome, plus any incomplete final cycle.
  Reject if over 15% of distinct eight-word spans already occurred in
  more than 15 accepted documents. Check normalized duplicates and
  approximate near-duplicates (low five-word shingle fingerprint bands,
  Jaccard threshold 0.7). This is not exhaustive paraphrase detection.
* Require the same length as an unweighted tutorial or FAQ record,
  replacing the weakest available score at that length. No gain from
  extra loss weight or extra training. The separate 337-token internal
  validation repair is copied from [Density](density1b.md). The raw
  Boundary arm has that overlap, so this is not a perfectly isolated
  one-variable experiment. Compare losses only on common clean rows.
* 14,345 scenarios survived: 2,859,227 quantitative and 1,155,007 causal
  tokens, **4,014,234 total**. Another 337 positions are the repair.
  3,959,727 IDs actually changed. All 3,423,665 weighted targets
  stayed fixed. The independent rank audit recovered the same exchange
  digest. Of 242,326 disjoint 16-token blocks in replaced text, 19,520
  were repeat occurrences versus 375 before. The cap is applied at
  admission, not a final frequency guarantee. This is still repetitive.
* No exact 32-token matches on the two fresh blind exams or the prior
  exam. In the separate [answer-generation check](../evaluation/hinge_transfer.py),
  all 704 first prompts were absent from the full generated candidate
  pool. Score every token of the answer including the period by greedy
  decoding. For the second answer, supply the correct initial answer
  and its explanation. This tests revision given a worked example,
  not autonomous two-step generation. Unseen families share the
  generator style, unlike the independent blind exam.

## Reproduction

Use the local prerequisites of [Density](density1b.md), its pinned
ranks for the 337-token repair and the Boundary ranks. Use Python 3.12
with assertions enabled and the repository's src, scripts and evaluation
directories on PYTHONPATH. No model files are in this repository.

```bash
python scripts/assemble_hinge.py "$CACHE"
python scripts/assemble_hinge.py "$CACHE" --audit
python evaluation/clarity_holdout.py "$CACHE" --check format-hinge1b
DATA="$CACHE/science-transfer"
RANKS="$CACHE/hinge1b/build/format-hinge1b"
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/seven.json" --seven
python scripts/science_overlap.py "$DATA" "$RANKS" "$OUT/reasoning.json" --reasoning
```

Use the isolated public-data research worker with the pinned
`--format-trial format-hinge1b`. For evaluation, use local receipts
and fresh directories:

```bash
for t in hinge invariant retest05; do
  python evaluation/score_focus_pairs.py "$CACHE" "$OUT/$t" "$HINGE" "$DENSITY" "$CLARITY" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial "$t" --device mps --assignment-margins
done
for m in boundary hinge; do
  python evaluation/hinge_transfer.py "$CACHE" "format-${m}1b" "$OUT/$m-transfer.json" --device mps
done
python scripts/score_reading_billion.py "$HINGE" "$CACHE" "$CACHE/arc-easy-4160597d.parquet" "$OUT/reading.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$HINGE" "$OUT/scores.json" --trial hinge
```
