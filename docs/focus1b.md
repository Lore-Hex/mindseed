# Focus: keep the reader, distill better explanations

**Status: built and audited, not trained.** This is a controlled change to
[Boundary](boundary1b.md), not a new score for MS-100M. We want to know
whether changing the quality of the prose alone can improve transfer. The
[previous blind run](blind1b.md) changed both the material and the loss
weights, making its reading regression hard to interpret.

[Selection manifest](../data/focus1b/inputs.json) |
[Audit](../data/focus1b/audit.json) |
[Source files](../data/distill500/sources.json) |
[Builder](../scripts/assemble_focus.py)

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

## What would count as progress?

Train from random initialization, MS-100M, seed 42, same schedule, Q8
export and scoring rules as the controls. The five-minute limit applies
to training only; measure order through verified local return separately.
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
