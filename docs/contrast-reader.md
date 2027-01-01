# Contrast: selecting evidence when the question changes

**Contrast is better at selecting the relevant title from competing
passages. It is not clearly better at finding and citing answers on its
own.** When given both passages, Contrast picked the right title for both
questions in both orders on 73/256 pairs, up from 10. When required to
search for itself, it scored just two more grounded answers across 768
real questions. Treat this as a reading candidate, not a replacement for
the general baseline.

[Results and per-item outcomes](../data/contrast-reader/results.json) |
[Original Relay scores](../data/relay-reader/results.json) |
[Scoring code](../scripts/score_titles.py)

## Results

| Same test | Relay | Contrast |
|---|---:|---:|
| Choose second title with two competing passages /1,024 | 385 | **586** |
| Both questions right in both passage orders /256 | 10 | **73** |
| Predict second title given only the correct first document /512 | 286 | 309 |
| Answer with both correct documents supplied /512 | 292 | 286 |
| Retrieved both documents, original /512 | 254 | 269 |
| Grounded answer, original /512 | 132 | 145 |
| Retrieved both documents, extra /256 | 127 | 118 |
| Grounded answer, extra /256 | 82 | 71 |
| Grounded across both sets /768 | 214 (27.9%) | 216 (28.1%) |
| Ownership via two searches /256 | 256 | 256 |
| Museum city via two searches /256 | 98 | 88 |

The competing-passage test measures the behavior most directly targeted by
the new examples. Contrast gained 64 complete groups and lost one. The
older Bridge model got 9/256 groups. The improvement did not transfer
reliably to the search loop. Across both question sets, 71 grounded answers
were gained and 69 lost. Reporting just the original 512 would hide the
reversal on the additional 256. Both sets are drawn from the same source.

With no competing passage, a different failure remains: Contrast repeated
the first query on 168/256 museum cases. Across the two natural sets, of
274 misses following a correct first hit, only 2 were repeated queries;
17 were invalid and 255 were other choices. The small synthetic library
is not representative of this failure mode.

| Other checks | Relay | Contrast |
|---|---:|---:|
| Extractive reading /800 | 342 (42.8%) | **373 (46.6%)** |
| Reading token F1 | 51.63% | 55.64% |
| Both answers right on the same passage /400 | 75 | 90 |
| Wrong abstentions on answerable items /800 | 81 | 49 |
| Correct abstentions on unanswerable items /224 | 59 | 46 |
| ARC-Easy /2,365 | **830** | 814 |
| Original and edited number both correct /80 | 47 | 60 |
| Both receipt fields correct /512 | 117 | 171 |
| Unfamiliar receipt layouts /512 | 2 | 3 |

We reran the same 800 reading prompts and classified each normalized
prediction as correct, "Not stated" or wrong. Among questions both models
attempted, Contrast fixed 93 answers and broke 79. Among changed abstentions,
23 went from abstaining to correct and 6 from correct to abstaining.
Thus 14 of the 31 net gains came from changed attempted answers and 17
from changed abstentions. The total number of wrong non-abstaining answers
was almost unchanged (377 to 378). ARC-Easy gained 149 items but lost 165.

**Next test:** keep the competing-passage examples, but vary which
sentence actually supports the answer in the second document. Include
matched cases where no sentence does. Score answer quality given the
right documents, missing-evidence refusals and autonomous retrieval
separately. Do not use the validation examples as training material.

## Time and cost

One non-confidential, public-data-only Verda FIN-03 Spot run on eight
B300s from commit `e15128e9a12ef1a65dae159f0212ff8082557660`.
The 99,307,776-parameter model trained on exactly 1,000,000,000 targets.
The local Q8 return also passed 8/8 ownership lookups with byte-verified
citations on the Mac CPU using llama.cpp b13733.

| Interval | Seconds |
|---|---:|
| CPU staging order to GPU order | 189.53 |
| GPU order to running | 39.70 |
| GPU order to guest access | 150.10 |
| GPU order to first observed step | 188.78 |
| Training loop | 177.23 |
| GPU order to encrypted checkpoint | 368.21 |
| Transfer and local verification | 36.17 |
| GPU order to verified cache | **404.38** |
| GPU order to deletion request | 405.57 |
| Cold staging order to verified cache | **593.90** |

The return beat the 450-second GPU cap but missed the 300-second goal.
Most of the 24-second improvement over Relay came from startup and
transfer, not training. Cold time excludes local curriculum preparation
and scoring. At the confirmed $47.52/hour, GPU order to deletion request
estimates $5.35, plus under one cent of staging CPU. This excludes disk,
network and billing adjustments. Account credit increased during the
test, so its delta is not a reliable charge. Both instances, the test
disk and the temporary key were verified gone.

## Recipe

We trained MS-100M from scratch, starting from the [Relay data
recipe](relay-reader.md) rather than its weights. Same architecture,
tokenizer, optimizer, 1,024-token context, seed 42 and 7,630 updates.
The intervention was to replace 24M out of 1B next-token targets, all
from Neon's 40M-token synthetic section. We did not add tokens or
fine-tune the resulting model.

| New second-search lessons | Matched pairs | Targets |
|---|---:|---:|
| HotpotQA train with competing evidence | 15,124 | 8,823,711 |
| Synthetic role assignments | 111,511 | 15,176,289 |
| **Total replacement** | **126,635** | **24,000,000** |

[Builder](../scripts/contrast_reader.py) |
[Full input manifest](../data/contrast-reader/inputs.json)

Each pair has two questions with exactly the same evidence and different
target search terms. Only the next search is supervised. For example:

> Nadia Flint wrote Cedar Chronicle. Arun Bell illustrated it.
>
> Where was the person who wrote Cedar Chronicle born? **Search: Nadia Flint**
>
> Where was the person who illustrated Cedar Chronicle born? **Search: Arun Bell**

In the synthetic source we also exchange the two names, keeping the
questions fixed. There is a third competing role in the generated records.
The examples are fictional, not biographical claims. Each prompt is a
separate training document. "Paired" describes the construction and
selection, not an auxiliary contrastive loss.

For natural examples we took 10,268 eligible HotpotQA training links,
shuffled the pool three times, and combined pairs of first documents.
We reject cross-document leaks of the other anchor, search target or
answer. Reusing a question with a new rival is deliberate. We apply the
existing reading/science overlap filter and reject long examples, duplicate
tokenized prompts and invalid search spans. The quota solver keeps
complete pairs; decoding the 253,270 records verified that each pair
retained the same evidence and different questions and titles.

We reused the 16M retained synthetic targets and their original masks,
plus the other 960M Relay targets. Packing order changes. All natural
search labels and a seeded one in eight synthetic pairs receive the
existing 32x label weight. The number of upweighted positions therefore
changes from 2,364,222 to 2,612,864. This is one recipe comparison, not
an isolated estimate of the effect of pairing or a many-seed result.

## How we scored it

The [original 512-question test](relay-reader.md#natural-questions) starts
from just a question, allows two literal title lookups against a local
index of 66,517 documents, and checks both document IDs in order plus
the normalized answer and an exact byte citation. We also use the next
256 eligible questions in the pinned order, without reusing a supporting
title. Neither set had an exact normalized question or ID match in the
90,447 HotpotQA training records. These are selected answerable questions,
not official HotpotQA scores or proof of no web-text overlap.

The new [competing-passage diagnostic](../scripts/score_titles.py)
pairs the original 512 questions without replacement, favoring overlap in
question words of four or more characters. Each prompt contains the two
first passages. The model must generate the annotated next title for
each question in each of the two passage orders. A group only passes if
all four are right. This is not an additional 1,024 independent examples,
and it does not grade the final answer. The pair order was pinned before
scoring Contrast. All comparisons use the same Q8 Metal decoder on Mac.

## Reproduce

Start with the [Relay inputs](relay-reader.md#reproduce) and the original
verified HotpotQA training shards in ORIGINAL. Keep all five Relay
section files under `$CACHE/relay-reader`. Use a fresh OUT. HOTPOT is
the [pinned validation file](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet)
and is only needed for scoring.

```bash
python scripts/contrast_reader.py generate "$CACHE" "$ORIGINAL" "$ARC" "$OUT"
python scripts/contrast_reader.py assemble "$CACHE" "$ORIGINAL" "$ARC" "$OUT"
```

Match the resulting rank digest against the published input manifest.
The isolated public experiment uses `scripts/public_boot.py --format-trial format-contrast1b`.
This is not a confidential worker. Do not use private inputs. After the
verified download, run these on the Mac with the local model and its receipt:

```bash
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/lookup.json" --lookup-titles "$HOTPOT"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/extra.json" --extra-titles "$HOTPOT"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/compete.json" --competing-titles "$HOTPOT"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/titles.json" --hotpot "$HOTPOT"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/probes.json"
python scripts/score_reading_billion.py "$RECEIPT" "$CACHE" "$ARC" "$OUT/reading.json"
```
