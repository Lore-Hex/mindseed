# Can MS-100M reason from supplied evidence?

**Neither model matched GPT-3 Small on any of the seven historical tasks.
Both failed the premise-change test.** Reading-comprehension scores
alone would have hidden this failure.

[Local scorer](../scripts/score_seven.py) | [Correctness by item](../data/seven/results.json) |
[Reasoning probes](../scripts/reasoning_probes.py) | [Follow-up blind experiment](blind1b.md)

We froze the two existing models before these evaluations. Each is a
99,307,776-parameter causal decoder trained from random initialization
on the same one billion token targets, seed 42. [Boundary](boundary1b.md)
reallocated loss weights from some refusals to longer answers relative
to [Anchor](anchor1b.md). One training seed does not establish which
recipe generalizes. No retrieval, fine-tuning, live inference API, cloud
rental or new training was used to score these models.

## Reasoning first

These extra probes are zero-shot, not chain-of-thought or official
leaderboard evaluations. They postdate both checkpoints. The comparison
column is the score from always choosing the most common label in the
split, calculated retrospectively. It is not a learned model.

| Task | Items | Anchor | Boundary | Most common label |
|---|---:|---:|---:|---:|
| FOLIO v0.0 validation | 204 | 30.9% | 31.4% | 35.3% |
| BBH navigation | 250 | 58.0% | 58.0% | 58.0% |
| BBH three shuffled objects | 250 | 33.6% | 37.2% | 35.2% |
| BBH Web of Lies | 250 | 50.8% | 51.2% | 51.2% |
| Web of Lies, initial premise reversed | 250 | 48.4% | 48.8% | 51.2% |
| Both versions correct | 250 pairs | 0 | 0 | 0 |

* Both models chose No on all 250 navigation questions. A nominal
  58% is not evidence of state tracking.
* For each Web of Lies problem, reverse the initial person's truthfulness,
  keeping the rest of the chain and final question unchanged. Each link
  preserves or negates the preceding truth value, so the correct answer
  must flip. Anchor chose No in 247 original and 249 reversed problems;
  Boundary chose No on all 500. Neither solved a single pair. This
  diagnoses a failure of the model-plus-readout, not an inability to
  represent logic under every possible prompt.
* [FOLIO](https://github.com/Yale-LILY/FOLIO) uses the original public
  validation release, not the newer gated version. Only the natural-language
  premises and conclusion are used. Rank True, False and Uncertain.
  [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) uses
  the original English inputs with option lists removed, scoring answer
  text rather than letters. Rank by the answer-prior ratio below. No
  exemplars or solver output are provided. These controls were added after
  looking at the science scores; they are not prospective blind tests.

## Seven historical measurements

Accuracy in percent. GPT-3 Small is the 125M-parameter model trained
on 300B tokens, not the 175B model. References are the zero-shot Small
column of [Brown et al., Table H.1](https://arxiv.org/pdf/2005.14165#page=63).
Each checkpoint was scored on 24,843 items. Treat these as reference
points, not an exact replication of OpenAI's implementation.

| Task | Split | N | Anchor | Boundary | GPT-3 Small |
|---|---|---:|---:|---:|---:|
| RACE-M | test | 1,436 | 39.1 | 38.7 | 42.1 |
| RACE-H | test | 3,498 | 30.8 | 30.8 | 35.2 |
| PIQA | validation | 1,838 | 58.6 | 57.4 | 64.6 |
| HellaSwag | validation | 10,042 | 28.3 | 28.1 | 33.7 |
| LAMBADA OpenAI | test | 5,153 | 18.3 | 18.1 | 42.7 |
| ARC-Easy | test | 2,376 | 38.2 | 36.3 | 43.6 |
| OpenBookQA | test | 500 | 31.6 | 31.6 | 35.6 |

**How much did the question matter?** On RACE-M, blanking the question
but leaving the article gave 37.2% and 37.0%. Restoring it gained Anchor
94 answers and lost 66, a net 28 of 1,436. Boundary gained 90 and lost 66.
Removing the article instead gave 28.0% and 26.7%. The ability to rank
passage-plausible answers can mask weak sensitivity to the actual question.
There was one top-score tie per model in each RACE-M condition. Keep both
controls; neither is a separate leaderboard result.

**What does completion measure?** In LAMBADA, the target word appeared
earlier in 4,235 contexts (case-insensitive match with non-word boundaries).
Anchor got 929 of those right, Boundary 923. On the other 918, they got
13 and 11. This is a diagnostic of narrative completion, not a measure
of general reasoning. Do not use these items to train the model.

## Protocol

* Verified the existing Q8_0 artifacts against both local receipts and
  the previous science hashes. Dequantized into the Mindseed decoder on
  Mac Metal. BOS, no EOS, first maximum on ties. Evaluate each candidate
  continuation independently, never including the answer key in the prefix.
* Follow the [paper's scoring rule](https://arxiv.org/pdf/2005.14165#page=10)
  for ARC-Easy, OpenBookQA and RACE: subtract the summed log likelihood of
  the same answer following a generic answer prefix from its summed log
  likelihood in context. Use `Answer:` for the science tasks and `A:` for
  RACE. Earlier per-token or character-normalized scores are not equivalent.
  ARC includes all 3-, 4- and 5-choice items. The GPT-3 contamination
  appendix lists 2,268 ARC-Easy items; this public version has 2,376.
* RACE uses one article and one question, never earlier gold answers from
  the same article. All choices see the same prefix. Keep BOS and the
  most recent context when necessary. 35 RACE-H items exceeded the 1,024
  positions; none were dropped. Exact shared prefix caches are used only
  for speed. The article/question controls use the untruncated middle split.
* PIQA and HellaSwag use mean log likelihood per answer token. Use the
  raw PIQA goal and [lm-eval's HellaSwag markup cleanup](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py).
  LAMBADA requires every piece of the final space-delimited word to be
  the greedy prediction, not just its first token.
* Independently checked 110 grades per checkpoint on CPU with unbatched
  full-prefix cross-entropy or greedy final-word decoding. Seven evenly
  spaced indices per task/condition, plus all non-four-choice ARC rows
  and the first truncated RACE-H item. All 220 grades agreed.

## Training overlap

[Scan](../scripts/science_overlap.py) the shared billion-token stream
after removing loss flags. For stems of at most 32 tokenizer pieces,
look for the entire token sequence in each training window. Otherwise
look for any of three 32-piece samples at the start, middle or end.
Scan RACE articles separately. No answer-option matching is used. This
is a warning screen: short phrases can match incidentally; absent matches
do not rule out paraphrases, shifted copies or shared sources.

We found four RACE-H items matching via article samples. All remaining
hits were stems shorter than 13 pieces: 10 RACE-H, 5 RACE-M, 227 PIQA and
29 OpenBookQA. No hits on the added reasoning probes. Dropping every
flagged question gave these exploratory scores (Anchor / Boundary):
30.7 / 30.9 on RACE-H, 39.3 / 38.9 on RACE-M, 59.3 / 57.9 on PIQA,
31.6 / 31.8 on OpenBookQA. Per-task indices and denominators are in
the results file. Do not substitute these scores for the full splits.

## Test transfer, not leaderboard optimization

1. Keep these public scores as descriptive baselines only. No prompt,
   loss, model, stopping point or curriculum selection on this suite.
   No single weighted average that lets factual recall compensate for
   failed reasoning. Treat near-chance behavior and label collapse as
   failures, not as selection signals for particular test items.
2. [Freeze the independent design](blind-curriculum-01.md) before any
   new training. Give a fresh implementation agent only that design,
   training code and input specifications. Do not expose this report,
   test files, model errors or evaluation prompts. A separate evaluator
   screens overlap and returns a pass/fail decision, not the questions.
   Record data and model hashes, training seed and timing before scoring.
3. Independently reserve unseen generator families, rule compositions,
   writing styles and real documents. Generate final items with fresh
   seeds after weights freeze. Test both sides of a changed premise,
   paraphrases and missing evidence. Compare against constant, lexical
   and question-free baselines. Use separate development tasks and
   report all predefined checkpoints/seeds, including failures.
4. No web access in these scores. Evaluate retrieval separately on a
   frozen, source-audited index excluding benchmark mirrors, worked
   solutions and answer keys. Send only the necessary factual subquery,
   never the full problem, choices or private notes. Keep evidence IDs
   and query logs for audit. Reject answer-bearing solutions and require
   separate premises for multi-hop questions. Compare no lookup, verified
   evidence, a changed decisive fact, and missing evidence. Use fresh
   private cases when leakage cannot be ruled out online.

The training loop took 177.24 / 177.27 seconds on eight B300s. GPU order
through verified local return took 424.74 / 421.98 seconds. Neither is a
five-minute end-to-end run; see [full timing including CPU staging](boundary1b.md#runtime).
The [blind follow-up](blind1b.md#time-and-cost) retained the existing
batch layout and measured 177.35 seconds training and 389.70 through return.

## Reproduce

In the project training environment, set EVAL to a separate evaluation
directory under the cache containing `ms-50m-1b/tokenizer.model`; set
ANCHOR and BOUNDARY to the two local JSON training receipts. Use an
empty OUT directory. Fetching requires network access; scoring and
overlap checks run offline. Use the public datasets under their own
terms, including [RACE's noncommercial research restriction](https://huggingface.co/datasets/ehovy/race).
This repository contains no evaluation passages or weights.

```bash
python scripts/score_seven.py fetch "$EVAL"
python scripts/score_seven.py fetch "$EVAL" --reasoning
python scripts/score_seven.py score "$EVAL" "$OUT" "$ANCHOR" "$BOUNDARY" --device mps
python scripts/score_seven.py score "$EVAL" "$OUT" "$ANCHOR" "$BOUNDARY" --device mps --tasks race-m --omit article
python scripts/score_seven.py score "$EVAL" "$OUT" "$ANCHOR" "$BOUNDARY" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$EVAL" "$OUT" "$ANCHOR" "$BOUNDARY" --device mps --tasks folio objects navigate lies lies-flipped
python scripts/science_overlap.py "$EVAL" "$CACHE/anchor1b/build/format-anchor1b" "$OUT/seven-matches.json" --seven
python scripts/science_overlap.py "$EVAL" "$CACHE/anchor1b/build/format-anchor1b" "$OUT/probe-matches.json" --reasoning
```

Use CPU instead of MPS by omitting the device argument. Overlap scans
require pyahocorasick. Each order string records correctness in source
order, not answers; exclusions are zero-based. Compare paired logic
results by counting positions that are 1 in both order strings.
