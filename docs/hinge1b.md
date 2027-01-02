# Hinge: what changes the answer?

[Manifest](../data/hinge1b/inputs.json) | [Rank audit](../data/hinge1b/audit.json) |
[Quantitative generator](../scripts/hinge_numbers.py) |
[Causal generator](../scripts/hinge_causes.py) |
[Selection](../scripts/assemble_hinge.py) |
[Independent test](../evaluation/transfer06.py)

**Result: do not scale this recipe.** The model learned the format
but did not solve a single pair of independent evidence changes.
On an easier task, when given the first answer and explanation, it
improved over Boundary but still lost to simply repeating the first
answer. It is not a replacement for Boundary.

[Training and public grades](../data/hinge1b/results.json) |
[Independent changes](../data/hinge1b/fresh.json) |
[Name changes](../data/hinge1b/invariant.json) |
[Older test](../data/hinge1b/retest.json) |
[Direct answers](../data/hinge1b/transfer.json) |
[Common losses](../data/hinge1b/holdout.json) |
[Overlap](../data/hinge1b/overlap.json)

## Did the model use the evidence?

Each independent pair has four options. A changed budget, location,
direction or condition requires the answer to change. The matched
control changes only a name. Count the pair as solved only if **both**
answers are correct. The prior column is the previous Density exam,
not the same questions. Its six earlier scores use archived predictions.

| Model | Correct /800 | Solved /400 | Changed /400 | False changes /400 | Name pairs solved /400 | Prior solved /400 |
|---|---:|---:|---:|---:|---:|---:|
| Anchor | 203 | 6 | 40 | 27 | 93 | 1 |
| Boundary | 197 | 0 | 4 | 21 | 88 | 1 |
| Focus | 202 | 0 | 3 | 2 | 101 | 1 |
| Reason | 203 | 0 | 3 | 22 | 96 | 1 |
| Clarity | 189 | 2 | 14 | 32 | 87 | 2 |
| Density | 199 | 0 | 0 | 1 | 99 | 2 |
| Hinge | 201 | 0 | 4 | 21 | 96 | 1 |

Hinge changed its answer 1% of the time for meaningful edits and
5.25% for name changes, exactly the rates of Boundary. These are
counts, not necessarily the same items. Its individual accuracy of
25.1% was close to uniform guessing (25%). Independent uniform guesses
would solve 25 pairs on average. Hinge's answers are highly correlated.
The sign of its preference shift favored the correct pairing in
221/400 cases vs 207/400 for Boundary, a diagnostic using the two
correct options after scoring. It is not a solution to the task.
On the prior test each solved one pair, with no overlap.

## Did it learn the worked examples?

No choices. First, score an exact answer from the problem alone.
Then give the correct initial answer and explanation regardless of
the first prediction and score the revision. Both must include the
final period. Each row uses the same questions for both models.

| Family type | Cases | Boundary first | Hinge first | Boundary revision | Hinge revision | Hinge both |
|---|---:|---:|---:|---:|---:|---:|
| Familiar, outcome changes | 288 | 0 | 87 | 0 | 62 | 11 |
| Familiar, outcome unchanged | 288 | 0 | 94 | 35 | 189 | 73 |
| Withheld, outcome changes | 64 | 0 | 1 | 0 | 4 | 0 |
| Withheld, outcome unchanged | 64 | 0 | 3 | 6 | 40 | 3 |

Boundary solved zero complete pairs. Hinge solved 84/576 in familiar
families, but just **3/128** in the two withheld families, all when the
outcome stayed the same. The revision totals alone (6 to 44 on the
withheld families) are misleading: simply repeating the supplied answer
would get 64/128. This post-hoc baseline exposes an easier strategy;
it does not prove Hinge copied the answer. Exact formatting can also
penalize a correct value with different punctuation.

## Reading and validation

| Measure | Boundary | Density | Hinge |
|---|---:|---:|---:|
| Exact answers /800 | 406 | 362 | 395 |
| Both questions /400 | 109 | 84 | 97 |
| Correct abstentions /224 | 44 | 47 | 59 |
| False abstentions /800 | 60 | 63 | 59 |
| Both number edits /80 | 59 | 60 | 55 |

The mean per-row cross-entropy across 21 common validation rows was
3.112 for Boundary and 3.108 for Hinge. Exclude the same three rows
flagged for overlap in earlier runs. No Hinge rows were flagged.
This small check does not rule out regressions elsewhere.

## Public benchmarks

Hinge did not reach the [published GPT-3 Small zero-shot
reference](https://arxiv.org/pdf/2005.14165#page=63) on any of the seven.
These are historical comparisons, not a matched GPT-3 rerun. Report
full splits in percent. Only the last column removes the common union
of flagged examples. No new matches were flagged relative to the earlier
union and none on the reasoning checks. This does not exclude paraphrases.
All 110 CPU checks agreed with the Metal scores.

| Task | Anchor | Boundary | Focus | Reason | Clarity | Density | Hinge | GPT-3 Small | Hinge screened |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| arc-easy | 38.22 | 36.32 | 38.43 | 35.52 | 37.88 | 36.24 | 39.02 | 43.6 | 927/2376 |
| openbookqa | 31.60 | 31.60 | 32.80 | 30.20 | 31.60 | 32.40 | 29.80 | 35.6 | 140/470 |
| piqa | 58.60 | 57.40 | 56.69 | 55.98 | 57.40 | 58.05 | 57.62 | 64.6 | 937/1605 |
| lambada | 18.28 | 18.13 | 19.12 | 19.12 | 19.23 | 21.44 | 19.13 | 42.7 | 986/5153 |
| hellaswag | 28.25 | 28.12 | 28.23 | 27.95 | 28.07 | 28.16 | 27.97 | 33.7 | 2809/10042 |
| race-m | 39.14 | 38.72 | 37.26 | 37.81 | 38.23 | 35.93 | 37.60 | 42.1 | 540/1431 |
| race-h | 30.76 | 30.79 | 30.39 | 29.87 | 30.96 | 31.28 | 30.47 | 35.2 | 1064/3484 |

ARC-Easy was the strongest improvement: 338 new successes and 274
losses over Boundary. Use the 2,376-item split above, not the separate
ARC diagnostic in the reading suite. Reading lost 40 complete pairs
and gained 28 vs Boundary. On RACE-M, Hinge scored 540/1,436 with
the question, 535 without it, and 386 without the article. Restoring
the question fixed 77 answers and broke 72.

FOLIO: 62/204, navigation: 145/250, shuffled objects: 83/250. Web of
Lies: 128/250 original, 123/250 flipped, just 2/250 right on both.
Of the four secondary targets, LAMBADA and name stability passed.
Reading and the five-point increase in decisive changes did not.
We cannot attribute the ARC gain to the new data alone from one run.

## What to try instead

After seeing aggregate grades, Neon recommended **not** increasing
the dose of these templates. Its alternative: derive about 45,000
verified edits (15M tokens) from diverse explanatory prose, with
equal numbers of decisive and irrelevant edits. Have an independent
verifier solve each version in isolation, without seeing the other
answer or the edit type. Compare to a matched prose control. Target
less than 0.5% repeated 16-token blocks; test on new, independently
written problems. Keep test content out of selection and generation.

This is a proposal, not a result. A suggested 4M-token pilot using
the last 200M training tokens would need a resumable 800M-token
Boundary state. We only retained the final Q8 inference model. It
cannot reproduce that control. A fair comparison would require fresh
training or a deliberately saved intermediate training state.

## Timing and cost

One seed (42), 99,307,776 parameters from scratch. Public or original
text only, **not attested**. Verda FIN-03 Spot, eight B300s. From the
GPU order: running 51.4s, reachable 161.8s, first step observed 201.6s,
last step 376.8s, encrypted checkpoint ready 381.4s, verified Q8 local
return **427.0s**. Training took **178.1s** (5.61M targets/s). GPU
order to verified return missed five minutes by 127.0s. CPU staging
added 377.2s, for **804.2s** total, excluding offline corpus preparation
and scoring. CPU SSH alone took 226.6s. GPU deletion was requested
at 429.0s; disposal of all test resources was confirmed at 556.0s.
The pre-existing detached volume stayed detached.

At $47.52/hour for the GPU node and $0.096/hour for CPU staging,
order through deletion request was about **$5.67** compute. The
provider account balance declined **$5.69** over the observed run.
That is not an itemized invoice.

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
python evaluation/clarity_holdout.py "$CACHE" --include-hinge --output "$OUT/holdout.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$HINGE" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$HINGE" "$OUT/scores.json" --trial hinge
```
