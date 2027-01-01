# Relay: reading and two searches in one billion tokens

**The best compromise so far for a reader that also searches.** Relay
recovered the reading loss of Bridge and kept nearly all of its grounded
HotpotQA lookups. It did not beat both baselines on everything. Most
questions still fail when the reader has to find its own evidence.

[Per-case outcomes and timing](../data/relay-reader/results.json) |
[Recipe](../scripts/relay_reader.py) | [Neon lessons](../scripts/neon_lessons.py)

## What the reader got right

| Same tests, from scratch | Balanced | Bridge | Relay |
|---|---:|---:|---:|
| Extractive reading /800 | 335 | 138 | **342** |
| Reading token F1 | 51.27% | 19.76% | 51.63% |
| Both questions on a passage /400 | 75 | 15 | 75 |
| Wrong abstentions on answerable questions /800 | 87 | 525 | 81 |
| Correct abstentions when unanswerable /224 | 69 | 172 | 59 |
| ARC-Easy /2,365 | **850** | 798 | 830 |
| Both original and edited numbers /80 | 60 | 36 | 47 |
| Receipt fields both correct /512 | 92 | 25 | 117 |
| Unfamiliar receipt layouts /512 | 2 | 0 | 2 |

One seed (42) per mix. The +7 answers over Balanced do **not** establish
a dependable reading improvement. The same number of passages had both
answers right, with 32 gained and 32 lost. On science, Relay gained 152
items but lost 172. Use Balanced as the general baseline. Relay is the
candidate to develop for document search, not a production assistant.

### Retrieval from 66,517 local documents

| Real questions, out of 512 | Balanced | Bridge | Relay |
|---|---:|---:|---:|
| Retrieved the right first document | 1 | 425 | 436 |
| Retrieved both, in order | 0 | 255 | 254 |
| Returned a quote, correct or not | 0 | 272 | 267 |
| Both documents and a correct, cited answer | 0 | **135** | **132** |

Relay got 44 cases that Bridge missed but lost 47 Bridge got right.
It retrieved both passages for 254 questions but got only 132 of those
answers right. Among the 182 failed second lookups after a correct start,
4 repeated the first query, 9 were invalid, and 169 chose another span
that did not resolve to the annotated title. Of those 169, only 5 selected
part of the right title and 11 contained it with extra words. The other
153 picked a different span (neither contains the other as whole words).
A quote is not proof of a correct answer.

| Diagnostic: supply evidence rather than search /512 | Balanced | Bridge | Relay |
|---|---:|---:|---:|
| Predict first title | 1 | 426 | 437 |
| Predict second title given correct first passage | 33 | 289 | 286 |
| Answer with first passage only | 0 | 0 | 0 |
| Abstain with first passage only | 9 | 1 | 5 |
| Answer with second passage only | 249 | 262 | 271 |
| Answer with both correct passages | 232 | 283 | 292 |
| All three predictions correct on same question | 0 | 136 | 134 |

### Controlled transfer

| Synthetic test /256 | Balanced | Bridge | Relay |
|---|---:|---:|---:|
| Direct owner, facts provided | 131 | 181 | 130 |
| Two-hop owner, competing facts provided | 128 | 128 | 127 |
| Two-hop owner with local searches | 0 | 227 | **256** |
| Museum city, both facts provided | 226 | 256 | 253 |
| Museum city, competing facts provided | 126 | 108 | 121 |
| Museum city absent, correctly abstained | 0 | 51 | 0 |
| Retrieved first museum passage | 0 | 256 | 256 |
| Retrieved both museum passages | 0 | 12 | 100 |
| Both passages and correct city | 0 | 12 | **98** |

Relay solved all 64 four-way ownership swaps **with the search tool**,
not with competing facts in one prompt. Only 14/64 museum groups were
fully right. It repeated the first search in 154 of its 156 second-hop
misses. The optional name rule from Bridge scored 253/256, but it was
designed on this directory and is excluded above. The first eight local
llama.cpp b13733 CPU checks got 8/8 ownership and 0/8 museum questions
right; the full tests used the same verified Q8 weights on Metal.

**Next experiment:** Hold the token budget fixed. Replace some synthetic
lookups with matched questions about the same passages that require
different second titles. Include cases where deleting a sentence removes
the answer, but keep the negative weight small. Measure both correct
refusals and wrong refusals. Do not train on validation misses.

## Time and cost

One non-attested public-data run, eight B300s on Verda Spot in FIN-03,
training commit `9912eacbc275f76f625dbb2e0a8e0bde1844b7ae`. MS-100M
has 99,307,776 parameters, a 1,024-token context and 7,630 optimizer
steps. Training from scratch averaged 5.64M targets/second.

| Interval | Seconds |
|---|---:|
| CPU staging order to GPU order | 168.77 |
| GPU order to running | 46.09 |
| GPU order to guest access | 158.04 |
| GPU order to first observed step | 198.86 |
| Training loop only | 177.38 |
| GPU order to encrypted checkpoint | 377.44 |
| Download and local verification | 51.26 |
| GPU order to verified local cache | **428.70** |
| GPU order to deletion request | 430.44 |
| Cold staging order to verified cache | **597.47** |

Inside the 450-second GPU cap, not the 300-second goal. Cold time
excludes building the input pack and offline evaluation. At $47.52/hour
the order-to-deletion GPU estimate is $5.68. CPU staging at $0.096/hour
adds less than a cent. Both VMs, the test volume and the temporary key
were confirmed gone. The early account balance change was $15.86,
not an itemized GPU charge. Do not treat the estimate as a settled bill.

## What changed

[Balanced](balanced-reader.md) could extract answers but seldom wrote a
usable search query. [Bridge](bridge-reader.md) learned the search format
and then answered "Not stated" on 525 of 800 answerable reading questions.
Relay tests whether keeping all the Balanced lessons, adding competing
passages and reducing the influence of repetitive labels can preserve both
skills. This is a joint intervention, not an ablation of any one change.

| Training material | Next-token targets |
|---|---:|
| FineWeb-Edu, deduplicated | 365,000,000 |
| Cosmopedia v2 | 291,396,688 |
| All prior Balanced framed lessons, including 96,230,104 FinePhrase prose targets | 231,517,823 |
| SQuAD train, paired with another passage on the same topic | 26,000,000 |
| Direct lookup / join / search from Bridge (8M / 12M / 20M) | 40,000,000 |
| HotpotQA training searches and answers | 6,085,489 |
| New two-document exercises from Neon | 40,000,000 |
| **Total** | **1,000,000,000** |

These are token positions, not unique facts. Some reading questions recur
in a different context. The 57,897 SQuAD pairs put the supporting paragraph
in random order with another from the same article that does not contain
the gold answer string. We favor distractors with overlapping question terms.

Neon wrote the [synthetic generator](../scripts/neon_lessons.py). It
constructs linked records in six domains: transit, publishing, newsrooms,
supply contracts, shipping and civic events. Each example can run forward
or backward. Similar names and competing relations make it risky to copy
the first name. For instance, two towns might host the opening and closing
of a festival. To name the clerk of the opening town, the reader must pick
the right town and distinguish its clerk from another official. The generator
checks literal support for each step and rejects early answer leaks. Each
step gets its own prompt with only the evidence available at that point.

No new negative examples. Previously marked labels keep their 32x weight;
for generated exercises we mark only a seeded one in eight, leaving the
rest at the normal language-model weight. This is not the same as applying
a uniform 4x loss. Of 1B positions, 2,364,222 get extra weight, compared
with 24,339,464 in Bridge. The [manifest](../data/relay-reader/inputs.json)
pins section counts, hashes and the eight-way partition digest.

## Natural questions

This diagnostic is **not** official HotpotQA or open-domain retrieval.
We sorted the [distractor validation split](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet)
by SHA-256 of question ID and fixed the first 512 eligible questions.
Each has two distinct annotated supporting titles. The first is explicit
in the question, the second in the first document but not the question.
The short answer occurs in the second document, not the first. No supporting
title repeats across the sample. We checked IDs and normalized questions
against 90,447 HotpotQA training rows: zero exact overlaps. This does not
rule out seeing the same subject in web pretraining. The selection favors
simple, verbatim lookups; it cannot establish general reasoning.

The [scorer](../scripts/score_titles.py) pins both the file and ID order.
It asks for the first title, then supplies the correct first document and
asks for the next title, then supplies both correct documents and asks for
the answer. Titles must match ignoring case and outer whitespace. Answers
use the reading benchmark's normalization. The strict score requires all
three predictions on the **same question**. We also remove one passage
at a time to check whether the extra context helps.

The separate end-to-end test starts with just the question. It builds a
local index from **all** the validation context documents, including the
distractors. We exclude 59 case-insensitive titles that refer to conflicting
bodies, leaving 66,517 titles. The [offline search loop](../scripts/bridge_lookup.py)
accepts a literal query from the question, then a literal query from the
first hit. Each must match a title exactly, ignoring case. No search hints,
name rule or fallback. The system must return the two annotated titles in
order and a correct answer with a byte-verified quote in the second hit.
Wrong queries, missing documents and overlong prompts do not get retries.
This tests title lookup, not fuzzy search or ranking.

## Reproduce

Use Python 3.12 and the [Bridge prerequisites](bridge-reader.md#reproduction).
Retain the Balanced cache and Bridge's direct, join and search files in
`$CACHE/bridge-reader`. Use a fresh output directory. HOTPOT is the
validation parquet linked above, not a training input.

```bash
python scripts/relay_reader.py generate "$CACHE" "$ARC" "$OUT"
python scripts/relay_reader.py assemble "$CACHE" "$ARC" "$OUT"
```

Check the output against the published input manifest. The public-only
worker uses `scripts/public_boot.py --format-trial format-relay1b` on the
same MS-100M training path as Bridge. Never use this non-attested worker
for private data. With a verified receipt and its local Q8 model on Mac:

```bash
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/probes.json"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/titles.json" --hotpot "$HOTPOT"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/index.json" --lookup-titles "$HOTPOT"
python scripts/score_reading_billion.py "$RECEIPT" "$CACHE" "$ARC" "$OUT/reading.json"
```
