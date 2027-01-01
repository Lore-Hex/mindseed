# Science transfer on MS-100M and the original MS-50M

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

## First checkpoints and direct answers

The [original 1B-token pair](education.md#ms-50m-and-ms-100m-public-benchmark)
trained on the same FineWeb-Edu, Cosmopedia and Python-Edu mix. We verified
both original Q8 hashes before scoring. Their training overlap with the
test questions has not been checked. [Additional scores and grades](../data/science-transfer/direct.json).

| Raw SciQ accuracy /1,000 | Full | No question | No passage |
|---|---:|---:|---:|
| First MS-50M | 67.4% | 72.7% | 39.9% |
| First MS-100M | 71.5% | 69.7% | 41.1% |

On the 92 items with **multiple** options mentioned in the passage,
the first MS-50M got 37 right with the question and 51 without. The
first MS-100M got 45 and 49, Anchor 77 and 54, Boundary 80 and 53.
This exploratory subset suggests the later readers use the question
to distinguish competing mentions. It does not establish why.

The [original SciQ paper, pp. 7-8](https://aclanthology.org/W17-4413.pdf)
deliberately separated multiple choice without the supplied passage
from direct answers with the passage. We ran a local direct-answer
check on **all 884 nonempty passages**, with the same items in the
first column below. This is not a replication of the paper's span
extractor or an official score.

| Model | Four choices /884 | No choices, exact /884 | Token F1 | Contains reference /884 |
|---|---:|---:|---:|---:|
| First MS-50M | 632 | 0 | 6.12% | 154 |
| First MS-100M | 671 | 0 | 6.52% | 164 |
| Distill500 | 825 | 418 (47.3%) | 60.21% | 601 |
| Anchor | 826 | 484 (54.8%) | 66.04% | 603 |
| Boundary | 830 | 480 (54.3%) | 66.52% | 628 |

The base models tended to continue writing: all 17 CPU spot checks per
base model reached the 16-token cap. Contains means the complete normalized
reference occurs as contiguous words anywhere in the output, not that
the answer is correct. On exact match Anchor gained 122 and lost 56
against Distill500, but gained 86 and lost 82 against Boundary.
These are single-seed comparisons on a test set already inspected.

For the original checkpoints use the same scoring functions with
`load_q8` and the corresponding `local.PROFILES` dimensions. To reproduce
the direct check on any of the five verified models, with the same
tokenizer and Metal device as above, use the script modules below:

```python
import reader_exam
import score_science
import score_wsp50
import torch

rows = [r for r in score_science.read_split(folder, "sciq") if r["support"].strip()]
prompts = [score_science.item(r, "sciq")[0] for r in rows]
ids = tok.encode(prompts, add_bos=True)
assert len(ids) == 884 and max(map(len, ids)) <= 1008
with torch.inference_mode():
    answers = score_wsp50.generate_ids(model, tok, ids, 16, batch=24, require_eos=False)
grades = [reader_exam.squad_scores(a, [r["correct_answer"]])
          for a, r in zip(answers, rows, strict=True)]
```

Score the entire greedy output to EOS or the cap, with one reference per
item. The direct correctness strings follow the filtered split order.
Unbatched CPU decoding every 53rd filtered item from index zero agreed
on all 85 exact-match grades across the five checkpoints.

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
