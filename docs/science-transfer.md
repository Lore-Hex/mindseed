# Science transfer on MS-100M

**A strong passage reader on this test, not a general science solver.**
We froze [Distill500](distill500.md), [Anchor](anchor1b.md) and
[Boundary](boundary1b.md) before adding these tests. All are local
99,307,776-parameter Q8 models trained from scratch on one billion
targets each. No examples, training updates, retrieval or paid inference
were used for this evaluation.

[Scores and per-item correctness](../data/science-transfer/results.json) |
[Local scorer](../scripts/score_science.py) | [Overlap check](../scripts/science_overlap.py)

## Full test splits

Each cell is raw accuracy / character-normalized accuracy, in percent.
Four options per question; a uniform random pick averages 25%. These are
answer rankings, **not** free generation.

| Test | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| [SciQ](https://huggingface.co/datasets/allenai/sciq), 1,000 | 87.1 / 86.1 | 88.2 / 87.3 | 88.0 / 86.1 |
| [OpenBookQA main](https://huggingface.co/datasets/allenai/openbookqa), 500 | 15.4 / 27.6 | 16.6 / 24.8 | 18.6 / 28.6 |

SciQ supplies a science passage when available. OpenBookQA uses the
question stem alone in this protocol. The two-question difference
between Anchor and Boundary on SciQ is
too small to use as a model selection rule. OpenBookQA is weak: raw
accuracy is below chance and length normalization only brings the
models near chance. No leaderboard equivalence is claimed.

## What does the passage buy?

These are **additional diagnostics** on the same 1,000 SciQ items, not
separate benchmarks. We keep the label and prompt format fixed and
blank only the indicated field. The first control was planned before
scoring; the question-removal check was added after seeing results.

| Raw accuracy | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Full task | 87.1% | 88.2% | 88.0% |
| Without passage | 46.1% | 46.7% | 44.1% |
| Without question | 77.9% | 76.0% | 75.8% |

The high score with no question is a warning. A literal matcher alone
expects 81.075%: case-fold, normalize to word sequences, and choose
uniformly among options mentioned as contiguous words in the passage,
or among all four if none match. This does not use the answer key to
select a choice.

* 116 questions have empty support. Of the rest, 727 have exactly one
  matching answer option, correct in 722 cases.
* In the remaining 157 nonempty passages (65 with no option mentioned,
  92 with multiple options mentioned), the literal rule expects 59.75
  correct (38.1%). Distill500, Anchor and Boundary got 122, 119 and 122
  correct. Boundary got 88 on this subset without the question and 54
  without the passage. These exploratory subsets are not fresh holdouts.
* Do not compare the 88% directly with Mindseed's 800-question reading
  check: that requires generating an exact answer rather than choosing
  among four supplied options.

## Method

The local scorer uses the zero-shot templates and choices from
[EleutherAI SciQ](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/sciq/sciq.yaml)
and [OpenBookQA](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/openbookqa/openbookqa.yaml).
This is a Mindseed implementation, not a run of the harness itself.
The model sees the prompt with BOS and each continuation separately,
never the key or option labels. Sum causal token log likelihoods for
the answer only, excluding EOS. Report both the maximum sum and the
maximum sum divided by the number of characters in the original option.
Keep the first maximum on ties. All rows are included, including nine
SciQ questions with repeated choice strings. We checked Boundary's
per-item correctness under both metrics on every twentieth item starting
at zero. Independent unpadded CPU cross-entropy agreed with batched
Metal on all 50 SciQ and 25 OpenBookQA questions.

We searched each 1,024-target training window for entire tokenized
question stems, ignoring loss-weight flags. Boundary has the same tokens
as Anchor. Both distinct corpora matched the same six-token SciQ question;
29 OpenBookQA stems appeared in at least one corpus, all seven tokens or
shorter. Short text can match incidentally. Excluding the union, raw SciQ
scores were 870/999, 881/999 and 879/999; normalized OpenBookQA scores
were 133/471, 119/471 and 139/471. This check does not rule out shared
sources, passage overlap, paraphrases or cross-window matches.

## Reproduce

Use the existing training and curation environment with PyArrow. Fetch
only public evaluation data into a separate directory, not the training
mix. The test revisions, sizes and SHA-256 hashes are pinned in the
script. Each score command checks its local Q8 model against its build
receipt. Use one output file per model. The default device is CPU.

```bash
python scripts/score_science.py fetch "$EVAL"
python scripts/score_science.py score "$EVAL" "$CACHE" "$RECEIPT" "$RESULT" --device mps
python scripts/science_overlap.py "$EVAL" "$CACHE/anchor1b/build/format-anchor1b" "$EVAL/anchor-matches.json"
python scripts/science_overlap.py "$EVAL" "$CACHE/distill500/build/format-distill500" "$EVAL/distill-matches.json"
```

The optional overlap scan uses pyahocorasick and the original rank
files. In the report, correctness strings follow source order, indices
are zero-based, and `no_exact_match` excludes the union of overlap indices.
`no_unique_match` includes only nonempty passages where `literal` finds
zero or multiple matching options. No dataset text or weights are published.
