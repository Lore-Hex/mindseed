# Focus: keep the reader, distill better explanations

**Better filtering did not produce better reasoning.** We trained
MS-100M from scratch on one billion targets. Replacing 5.97% of
[Boundary](boundary1b.md) with less repetitive source explanations
reduced exact short answers from 406 to 381 of 800. On a fresh test,
the model kept the same answer in 381 of 400 cases where one change
to a premise required a different answer. The
[previous blind run](blind1b.md) changed both the material and the loss
weights. This time we held the loss weights fixed.

[Selection manifest](../data/focus1b/inputs.json) |
[Audit](../data/focus1b/audit.json) |
[Source files](../data/distill500/sources.json) |
[Builder](../scripts/assemble_focus.py) |
[Run and scores](../data/focus1b/results.json) |
[Independent predictions and grades](../data/focus1b/pairs.json)

## GPT-3 Small comparison

**Focus trails GPT-3 Small on all seven tasks.** It beat both local
controls on three. Below are zero-shot percentages on
[the same splits and scoring protocol](seven.md#protocol). The last
column is [Brown et al., Table H.1](https://arxiv.org/pdf/2005.14165#page=63),
not a local run. The original evaluation code and some splits differ.
One training seed per recipe is not enough to attribute small gains
to better training text. The [report script](../scripts/report_focus.py)
checked 110 item grades across 14 conditions using unbatched CPU
inference. All matched the Metal scores.

| Task | Focus correct | Anchor | Boundary | Focus | GPT-3 Small |
|---|---:|---:|---:|---:|---:|
| RACE-M | 535/1,436 | 39.1 | 38.7 | 37.3 | 42.1 |
| RACE-H | 1,063/3,498 | 30.8 | 30.8 | 30.4 | 35.2 |
| PIQA | 1,042/1,838 | 58.6 | 57.4 | 56.7 | 64.6 |
| HellaSwag | 2,835/10,042 | 28.3 | 28.1 | 28.2 | 33.7 |
| LAMBADA | 985/5,153 | 18.3 | 18.1 | 19.1 | 42.7 |
| ARC-Easy | 913/2,376 | 38.2 | 36.3 | 38.4 | 43.6 |
| OpenBookQA | 164/500 | 31.6 | 31.6 | 32.8 | 35.6 |

An extra five ARC-Easy answers over Anchor hides 333 gains and 328
losses. On RACE-M, removing the question left 525 correct. Restoring
it gained 84 answers but lost 74. Removing the article instead left
393 correct. This is consistent with weak use of the specific question.

**Overlap sensitivity.** Excluding the union of flagged items from
all three local scores gives the following percentages. The remaining
three tasks had no flagged items. The reference cannot be rescreened.

| Task | Kept | Anchor | Boundary | Focus |
|---|---:|---:|---:|---:|
| RACE-M | 1,431 | 39.3 | 38.9 | 37.4 |
| RACE-H | 3,484 | 30.7 | 30.9 | 30.4 |
| PIQA | 1,607 | 59.4 | 57.9 | 56.6 |
| OpenBookQA | 471 | 31.6 | 31.8 | 33.1 |

### Other diagnostics

| Correct | Anchor | Boundary | Focus |
|---|---:|---:|---:|
| Exact short answer / 800 | 382 | 406 | 381 |
| Correct refusal on missing evidence / 224 | 72 | 44 | 53 |
| Both number edits / 80 | 53 | 59 | 58 |
| Local ARC-Easy diagnostic / 2,365 | 865 | 815 | 815 |
| FOLIO validation / 204 | 63 | 64 | 58 |
| BBH navigation / 250 | 145 | 145 | 145 |
| BBH shuffled objects / 250 | 84 | 93 | 93 |
| BBH Web of Lies / 250 | 127 | 128 | 127 |
| Initial premise reversed / 250 | 121 | 122 | 124 |
| Both versions correct / 250 | 0 | 0 | 1 |

The separate 2,365-item ARC diagnostic uses a different scorer. Do
not compare it to the 2,376-item historical reference. Given the loss
of 25 short answers relative to Boundary, keep Boundary for extraction.
For a next experiment, use multiple questions about each source passage
that require different evidence. Keep these tests out of training.

## Fresh reasoning test

The training pack was frozen at [29e1d95](https://github.com/Lore-Hex/mindseed/commit/29e1d95996f0f132d61609e7c4d2c9f05486353e).
An independent evaluator without the curriculum or scores created
[four problem families](../evaluation/focus_generalization.py) and
[reconstructed the answers from the text](../evaluation/test_focus_generalization.py).
Before inspecting predictions we fixed seed 572181609039, 100 pairs per
family, and the primary score: both versions right. One word or number
changes; the question and four answer options are identical. Answer
positions are balanced within each family.

| Model | Individual / 800 | Prediction changed / 400 | Both correct / 400 |
|---|---:|---:|---:|
| Anchor | 191 | 25 | 0 |
| Boundary | 198 | 32 | 4 |
| Focus | 201 | 19 | 1 |

Focus got 58/200 individual amenities, 45/200 packing, 55/200 routing
and 43/200 scheduling items right. All five pair successes across
the three models were on packing. With four choices, independent uniform
guesses would average 200 individual and 25 paired successes. But these
predictions were highly correlated: a random guesser that changed its
answer only 19 times would expect 19/12 = 1.58 pairs right. No model
demonstrated reliable transfer. Do not reuse these items for training.

We ranked each answer text by its conditional log likelihood minus
its log likelihood after the generic answer prefix, just as in the
[blind experiment](blind1b.md). No retrieval, examples or tools.
There were no ties. The evaluator independently reproduced the counts
from anonymized option indices (A = Boundary, B = Focus, C = Anchor).
The [overlap scan](../evaluation/check_unseen.py) found no exact
32-token in-window match between the 800 prompts and any of the
three training streams. This does not exclude paraphrases or shorter
overlaps. These problem families differ from Blind 01's; do not
compare rates across the two tests.

## Time and cost

One public-data-only, **non-attested** Verda Spot run in FIN-03, eight
B300s. The loop took **177.24 seconds** (5.64M targets/s). The user
would not have a model in five minutes: the verified local Q8 return
took **390.99 seconds** from GPU order, or **590.39 seconds** from
ordering the temporary CPU staging VM. These clocks exclude preparing
the corpus locally and scoring on the Mac.

| Event | Seconds from GPU order |
|---|---:|
| Provider reported running | 41.37 |
| Guest reachable | 150.93 |
| First step observed | 192.08 |
| Final step observed | 366.36 |
| Encrypted checkpoint available | 369.98 |
| Local download verified | 390.99 |
| Deletion requested | 392.39 |
| Temporary instance, disk and key confirmed gone | 629.52 |

With the same post-first-step time, the first observed step needs to
arrive by 101.09 seconds to meet five minutes. Reaching a running VM
is not the same as being able to start work. Encryption of the
download is not remote attestation.

GPU time through the delete request was about $5.18 (392.39 s at
$47.52/h); the staging VM about $0.005 (182.13 s at $0.096/h).
Verda account credit fell by **$5.20** through cleanup, not an itemized
invoice. The independent inventory check found no instances, no test
key and only the original detached volume. No weights are published.

## What changed

| Component | Targets |
|---|---:|
| Preserved in place from Boundary | 940,318,192 |
| Source explanations in place of weaker tutorials | 50,532,068 |
| Source explanations in place of weaker FAQs | 9,149,740 |
| **Total** | **1,000,000,000** |

The 162,651 new lessons come from 89,157 hostnames. They replace whole
documents of the same length in the same positions. The updated lessons
account for 5.97% of the budget; 58,938,835 individual token IDs changed.
The two counts differ because boundary symbols and some interior tokens
agree. All 3,423,665 boosted targets remain at their original positions.
The pack preserves all eight rank layouts, every step's target counts,
and 976,563 distinct nonempty training windows.

### Distillation

1. [Screen](../scripts/focus_passages.py) 4,014,000 documents in 60 pinned
   FinePhrase shards. Their own source token counts sum to 4,131,634,853,
   not directly comparable to the student's tokenizer. Reserve the entire
   earlier Distill500 source ledger, including its dropped lessons.
2. Use the existing teacher rewrite as a guide to the salient concepts.
   Find a contiguous explanatory passage in the original. Require overlap
   on at least five distinct content terms and at least 18% of the
   passage's terms. Rank using [explanatory structure](../scripts/blind_prose.py),
   term agreement, and the original education score. **Only the original
   passage** supplies new training text, with line joining and tokenizer
   normalization. No teacher inference, added answers or benchmark prompts.
3. The first screen kept 301,576 candidates (108,748,393 targets).
   A first-pass spot check found a download listing with excellent
   terminology overlap. The final filter screens for site boilerplate
   and bursts of unusual adjacent tokens. It counts token pairs in the
   first 32M targets of the pinned Balanced Reader Cosmopedia stream.
   Pairs seen fewer than twice there count as unusual. Reject if the
   integer rate exceeds 155 per thousand, or any 32-pair span has over
   12 such pairs. This can also discard good technical writing.
4. Match the best available passages to weaker, unweighted rewrites.
   Penalize outlines, missing-document references and vocabulary with
   little support in the source. Deduplicate new documents by ID,
   normalized parent and 32-token beginning, middle and ending samples.
   Limit new contributions from any hostname to 125,000 targets. Reject
   candidates with no eligible slot, rather than padding or truncating.
5. Use held-out text only for rejection. The earlier SQuAD, ARC-Easy and
   HotpotQA screens plus normalized 13-word spans from the historical
   tasks and reasoning probes excluded 82 additional candidates. The
   counts are first rejection reasons. Short phrases, paraphrases and
   unrecognized copies can still pass. Neither support nor fluency
   establishes factual correctness.

Source and attribution: [HuggingFaceFW FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase/blob/78cf4a5ed0099214979c094c963e699c19163838/README.md),
based on FineWeb-Edu, with existing SmolLM2 rewrites. Follow the
[underlying data terms](distill500.md#what-was-distilled). Apache-2.0
applies to the code, not third-party documents. Do not publish the
local corpus or weights with the code.

### Independent pack checks

The [auditor](../scripts/audit_focus.py) reads both sets of pinned ranks,
locates every difference independently of the builder, and checks the old
and new whole-record digests against a local ledger. It rejects unaccounted
changes, including changes to the loss masks or previous-window inputs.

Within the **exchanged text only**, compare disjoint 16-token blocks
from the start of each lesson, excluding BOS, EOS and incomplete tails.
Each side has 3,633,658 blocks. Extra occurrences beyond the first fell
from 9,295 (0.256%) to 882 (0.024%). The most frequent block fell from
1,400 uses to 11. This measures one form of repeated wording, not an
improvement in reasoning or a whole-corpus duplication rate.

The local JSONL has 162,651 lines. Retokenizing each text with the pinned
tokenizer and BOS/EOS reproduced **every** replacement's SHA-256 digest.
The export is 260,810,635 bytes. Its SHA-256 is
`d8074894fe5dd1fcc3813e271aee8ded21f86862e84248817efb1f9b2e92d3a4`.

### Overlap audit

We ran the [same full-pack screen](seven.md#training-overlap) on all
eight ranks. There were no historical question matches of 13 or more
tokens under that sampling rule. Four RACE-H article flags (581-584)
come from the same article's middle sample: 32 consecutive whitespace
tokens (ID 8083). No start or end sample matched for that article.
This is a formatting collision, not evidence of a copied article.

Shorter matches were common: 230 PIQA, 29 OpenBookQA, 4 RACE-M and
9 RACE-H. Compared with the identical unweighted Anchor and Boundary
stream, four PIQA flags are new (467, 1005, 1342, 1451). These are
five- or six-token phrases. Neither full answer choice occurred verbatim
in their matching candidate passages. This does not rule out semantic
overlap. [Keep the flags](../data/focus1b/overlap.json) and report the
full scores alongside a sensitivity check excluding the union of
flagged items across all compared models.

## Protocol fixed before scoring

Train from random initialization, MS-100M, seed 42, same schedule, Q8
export and scoring rules as the controls. Time training separately
from GPU order through verified local return, with a five-minute goal.
No retrieval. Publish all [seven zero-shot comparisons](seven.md), not
just wins. Compare against both controls and [GPT-3 Small, Table H.1](https://arxiv.org/pdf/2005.14165#page=63)
task by task. Beating one score does not establish superiority overall.

For generalization, reserve new problems from an independent evaluator
before inspecting the new model. Score both sides of changed premises.
Use the previous public tests for diagnostics, not fresh blind evidence.
Check reading, missing evidence, and sensitivity to a missing question
or article. Do not choose between prompts, checkpoints or seeds based
on public scores.

## Rebuild

Use a clean cache with the [Boundary inputs](boundary1b.md#reproduction),
including the Distill500 sources and ledger, the Anchor frames and
Balanced Reader Cosmopedia tokens. Install the existing train and
curate dependencies plus pyahocorasick. Use the [frozen evaluation
files](seven.md#reproduce) in `$CACHE/science-transfer` for exclusions.
No network or GPU is needed after acquiring the inputs.

```bash
python scripts/focus_passages.py "$CACHE" --workers 10
python scripts/assemble_focus.py "$CACHE"
python scripts/audit_focus.py "$CACHE" --export "$CACHE/focus1b/build/focus-lessons.jsonl"
RANKS="$CACHE/focus1b/build/format-focus1b"
python scripts/science_overlap.py "$CACHE/science-transfer" "$RANKS" "$CACHE/focus1b/seven.json" --seven
python scripts/science_overlap.py "$CACHE/science-transfer" "$RANKS" "$CACHE/focus1b/reasoning.json" --reasoning
```

The local JSONL contains the changed passages only. Each line includes
shard name, zero-based row, number of targets and decoded text. The
full training pack is in `$CACHE/focus1b/build/format-focus1b`. Use
`--format-trial format-focus1b` in the public research runner. The
private hosted job is unchanged.

### Reproduce the scores

Use local receipts and the matching Q8 checkpoints on the Mac. Start
with a new output directory; these commands do not order a GPU.

```bash
FOCUS="$CACHE/focus1b/format-focus1b-blocks/format-focus1b.json"
ANCHOR="$CACHE/anchor1b/format-anchor1b-blocks/format-anchor1b.json"
BOUNDARY="$CACHE/boundary1b/format-boundary1b-blocks/format-boundary1b.json"
DATA="$CACHE/science-transfer"
OUT="$CACHE/focus-evaluation"
mkdir "$OUT"
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/pairs" "$ANCHOR" "$BOUNDARY" "$FOCUS" --device mps
python scripts/score_reading_billion.py "$FOCUS" "$CACHE" "$CACHE/arc-easy-4160597d.parquet" "$OUT/reading.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$FOCUS" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$FOCUS" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$FOCUS" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$FOCUS" "$OUT/scores.json"
```

Without weights, `python evaluation/test_focus_generalization.py` checks
the generated answer keys and recomputes individual correct, both
correct and answer changes from the published predictions.
