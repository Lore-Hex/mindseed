# Anchor: answering only when the passage supports it

Anchor changes 140M targets in [Distill500](distill500.md). The goals are
440 correct reading answers out of 800, recovery of the ability to say
"Not stated." when support is missing, and preservation of the gains in
finding and checking a second fact. These are separate tests. A correct
refusal does not by itself demonstrate comprehension.

[Matched results](../data/anchor1b/results.json) |
[Dataset manifest](../data/anchor1b/inputs.json) |
[Source pins](../data/anchor1b/sources.json) |
[Builder](../scripts/assemble_anchor.py)

## Did it work?

**No on the 55% reading target. Yes on several search tasks. Refusal
recovered but overshot.** Keep Distill500 as the reading reference.
The two MS-100M runs used 99,307,776 parameters, random initialization
with seed 42, the same tokenizer, 1,024-token context, optimizer, kernels,
7,630 steps, and local Q8 scoring on the same prompts. One seed and
repeated use of these held-out sets limit what we can conclude.

| Test | Distill500 | Anchor |
|---|---:|---:|
| Exact reading /800 | 398 (49.75%) | 382 (47.75%) |
| Reading token F1 | 58.81% | 58.54% |
| Both correct /400 passages | 105 | 97 |
| Wrong refusals /800 answerable | 74 | 67 |
| Correct refusals /224 unanswerable | 70 | 72 |
| Shortest reference one word /378 | 209 | 206 |
| Shortest reference two words /204 | 110 | 106 |
| Shortest reference three or more words /218 | 79 | 70 |
| ARC-Easy /2,365 | 829 | 865 |
| Number before and after edit /80 | 63 | 53 |
| Both receipt fields, familiar /512 | 60 | 30 |
| Both receipt fields, unfamiliar /512 | 24 | 9 |
| Competing second title /1,024 | 599 | 627 |
| Both questions and both orders /256 | 70 | 77 |
| Next title given first document /512 | 327 | 322 |
| Answer given both documents /512 | 286 | 302 |
| Both supporting documents found /768 | 417 | 413 |
| Both found and answer correct, original /512 | 154 | 161 |
| Both found and answer correct, extra /256 | 83 | 92 |
| Both found and answer correct, combined /768 | 237 | 253 |
| Two-search ownership, synthetic /256 | 224 | 256 |
| Two-search museum city, synthetic /256 | 93 | 160 |

Anchor gained 79 exact answers and lost 95. Resampling the same
400 passages in pairs using the [Distill500 procedure](distill500.md#rebuild)
gives a 95% interval of -5.25 to +1.125 percentage points for the
observed -2 point change. This is sample uncertainty, not training
variance. Nine of the 16 net losses came from longer answers.

ARC-Easy gained 169 and lost 133. The local HotpotQA search score
gained 84 and lost 68, despite finding both documents four fewer times.
The bigger synthetic gain did not transfer at that magnitude to real
passages. Neither search test uses live web results.

## When should the reader refuse?

Each short pair supplies three sentences. Each two-step pair needs a
connection between facts. The supported version must elicit the correct
answer and the unsupported version must elicit "Not stated." for a pair
to pass. The confirmed quote rule is a separate check: a stable sentence
choice under three rotations plus a unique literal span, not proof of
answer correctness.

| Test | Distill500 | Anchor |
|---|---:|---:|
| Short: exact answer /512 | 222 | 183 |
| Short: correct refusal /512 | 19 | 439 |
| Short: wrong refusal /512 | 6 | 257 |
| Short: answer and refusal both right /512 | 9 | 157 |
| Short: confirmed false quotes /512 | 70 | 24 |
| Short: confirmed pairs /512 | 222 | 175 |
| Two-step: exact answer /256 | 157 | 144 |
| Two-step: correct refusal /256 | 0 | 203 |
| Two-step: wrong refusal /256 | 0 | 49 |
| Two-step: answer and refusal both right /256 | 0 | 112 |
| Two-step: confirmed false quotes /256 | 3 | 0 |
| Two-step: confirmed pairs /256 | 151 | 116 |

Both models were decoded again on these pairs to count wrong refusals.
The additional check reproduced the exact, correct-refusal and joint
totals in all four groups. See `refusal_check` in the results. The
separate guide examples still got zero explicit refusals out of 48
for both models. The refusal improvement is specific to the format.

**Next control:** keep the questions and contexts fixed, lower the
extra weight on "Not stated." labels only and compare against this run.
Require both supported accuracy and missing-evidence specificity, plus
the joint score. More refusals alone would reward the wrong behavior.

## Time and cost

One Verda FIN-03 8xB300 Spot node, non-attested, public data only.
Delivery ends when the Mac has decrypted and checked the local Q8.
It excludes curriculum preparation and subsequent offline tests.
The training loop is inside the GPU interval, not added to it.

| Interval or milestone, seconds | Distill500 | Anchor |
|---|---:|---:|
| Successful CPU staging order to GPU order | 286.54 | 310.85 |
| GPU order to provider reporting running | 51.61 | 45.80 |
| GPU order to guest connection | 162.44 | 156.49 |
| GPU order to first observed step | 199.66 | 195.37 |
| Training loop only | 177.57 | 177.24 |
| GPU order to encrypted checkpoint | 380.24 | 374.11 |
| GPU order to verified local Q8 | 418.37 | 424.74 |
| GPU order to deletion request | 420.39 | 426.46 |
| GPU order to confirmed cleanup | 547.67 | 555.89 |
| Successful CPU order to verified local Q8 | 704.91 | 735.59 |
| First CPU attempt to verified local Q8 | 1,031.76 | 1,760.15 |

Anchor trained at 5.64M targets/s. GPU delivery met 450 seconds but not
five minutes. Two CPU-only uploads were stopped after 417 and 447 seconds
as long-running transfers slowed. The successful upload used short
connections with SHA-256 checks on 8 MiB blocks, recombined files and
uncompressed partitions. We confirmed the test instances, disks and keys
were gone; the pre-existing detached disk was left alone.

At $47.52/hour from order to deletion request the GPU estimate is
$5.63. CPU staging across all attempts at $0.096/hour adds about $0.03.
The account balance fell $5.69. That is not an itemized invoice and
may include storage, rounding or other charges.

## Training mix

| Selection | Targets |
|---|---:|
| Earlier reading, search and two-fact lessons, unchanged | 343,603,312 |
| Distill500 tutorials and sentence-selection cards | 270,000,000 |
| Retained ranked FAQ rewrites | 170,000,000 |
| Retained FineWeb-Edu and Cosmopedia | 76,396,688 |
| SynQA and AdversarialQA full-paragraph answers | 32,000,000 |
| Human unanswerable and sentence-removal pairs | 13,000,000 |
| FAQ and numbered selection pairs | 9,000,000 |
| HotpotQA missing connection and missing final fact | 6,000,000 |
| English and Simple English encyclopedia explanations | 80,000,000 |
| **Total** | **1,000,000,000** |

Of the 60M replacements for always-answerable FAQ text, 32M teach
short-answer extraction in full passages. The other 28M include 84,038
pairs. Each pair contains one answerable question and a second with
insufficient evidence. Pair members are selected together but trained
as independent examples. The packer never cuts an example to fill a quota.
Only some answer labels receive the extra loss multiplier, never prompt
text. The total weighted targets changed from 2,950,946 to 3,423,665.
This is a comparison of curricula, not a controlled attribution to one source.

### Questions

We used the training splits of Bartolo et al.'s
[SynQA](https://huggingface.co/datasets/mbartolo/synQA)
([paper](https://aclanthology.org/2021.emnlp-main.696/)) and
[AdversarialQA](https://huggingface.co/datasets/UCLNLP/adversarial_qa).
These are new questions about **existing training paragraphs**, not
new independent passages. We require an exact context from SQuAD training,
a single answer span at the supplied character offset, a unique occurrence,
and lexical overlap between the question and supporting sentence. We
exclude normalized question repeats, unsupported dates, unknown target
tokens and ambiguous references. Vocabulary and overlap filters favor
literal extraction and can discard valid paraphrases.

A positive question can recur in a different format, for instance
with just three sentences. Human negatives use a SQuAD 2.0 training
question marked unanswerable for that same paragraph. Removal negatives
replace the answer sentence with another sentence from the source.
FAQ prompts use Q/A instead of Question/Answer. Numbered selectors use
zero for missing evidence. [HotpotQA chains](trace-reader.md) remove
one annotated link; the answer itself can still be visible. The new
task for these chains is to answer or refuse in words, not just pick
a sentence number. These transformations give imperfect labels. A
missing annotated sentence does not rule out all alternate inferences.

Checks on the decoded export:

* 51,572 of 134,529 new full-passage answers have at least three words
  after SQuAD normalization. In the reading test, 218 of 800 questions
  have no shorter accepted answer.
* The 12,308 numbered positives select the first, second and third
  sentence 4,177, 4,081 and 4,050 times. All corresponding negatives
  select zero.
* The 12,207 human pairs keep the same context and change the question.
  The 28,858 removal pairs keep the question and remove the answer span.
* The answer occurs as a whole-word span in all 7,183 missing-link
  negatives, but in none of the 7,146 missing-final-fact negatives.
  A reader that just checks for an answer string cannot pass both.

### Explanations

We screened 1,335,807 articles from the November 2023
[Wikimedia Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia).
We excluded matching normalized titles from SQuAD and HotpotQA validation
contexts and applied the existing held-out overlap exclusions. These checks
are not a guarantee against paraphrases. We kept at most three paragraphs
per article and rewarded causal and explanatory language, science terms,
and complete prose. The score is not a fact check. From 218,294,239
eligible targets we selected 70M English and 10M Simple English targets
in 420,000 intact title-prefixed paragraphs. The selection deduplicates
normalized opening words across those two sets.

## Reproduction

Use the [Distill500 prerequisites](distill500.md#rebuild) and keep the
prior build at `$CACHE/distill500/build`. ORIGINAL is the verified
HotpotQA training-shard folder used for [Trace](trace-reader.md).
Use a new output directory. Python 3.12+, training and curation packages,
NumPy 2, PyArrow and pyahocorasick are required. Only the first step
downloads files.

```bash
A="$CACHE/anchor1b"
python scripts/anchor_sources.py "$A/source"
python scripts/anchor_prose.py "$A"
python scripts/anchor_qa.py "$A" "$ORIGINAL"
python scripts/assemble_anchor.py "$A"
python scripts/read_anchor.py "$A/build" "$A/mindseed-anchor-140m.jsonl.zst"
```

Check the resulting rank-list digest against the public pin in
`scripts/bench_8gpu.py`. The public worker uses
`scripts/public_boot.py --format-trial format-anchor1b`. Use the six
[Contrast scorers](contrast-reader.md#reproduce) plus the [Evidence](evidence-reader.md#reproduce)
and [Trace](trace-reader.md#reproduce) tests on the verified local Q8.
To reproduce the answer-length breakdown without weights, use
`python scripts/reading_lengths.py "$CACHE" data/anchor1b/results.json`.
It checks the prompt digest before matching the published per-question
outcomes to each question's shortest normalized reference.

The local JSONL export groups matched questions and includes a source
shard key, zero-based row and line for encyclopedia excerpts. It contains
decoded training text, not weights. Source licenses and attribution
requirements apply independently of the Apache-2.0 code. The repository
contains metadata and reproduction code, not the text or model.
