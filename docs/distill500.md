# Distill500: half a billion new training targets

We replaced half the [Trace](trace-reader.md) curriculum while keeping
MS-100M at one billion targets. In one training run the model got more
reading and two-search questions right than both earlier readers, but
got worse at extracting two receipt fields. We did not train a standalone
Trace control, so the results measure the whole curriculum change.

[Scores and per-item outcomes](../data/distill500/results.json) |
[Contrast](contrast-reader.md) | [Evidence](evidence-reader.md)

## Matched results

All three models started from scratch with seed 42. They used the same
99,307,776 parameters, tokenizer, optimizer, 1,024-token context, 7,630
updates and Q8 evaluation on the Mac. The data, ordering and distribution
of weighted targets vary. These are reused held-out tests, not a blind
evaluation or a comparison over multiple training seeds.

| Test | Contrast | Evidence | Distill500 |
|---|---:|---:|---:|
| Reading, exact /800 | 373 | 347 | 398 |
| Reading, token F1 | 55.64% | 51.61% | 58.81% |
| Both questions right /400 passages | 90 | 84 | 105 |
| Wrong refusals /800 answerable | 49 | 111 | 74 |
| Correct refusals /224 unanswerable | 46 | 69 | 70 |
| ARC-Easy /2,365 | 814 | 849 | 829 |
| Number before and after edit /80 | 60 | 58 | 63 |
| Both receipt fields, familiar /512 | 171 | 75 | 60 |
| Both receipt fields, unfamiliar /512 | 3 | 32 | 24 |
| Competing second title /1,024 | 586 | 585 | 599 |
| Both questions and both passage orders /256 | 73 | 72 | 70 |
| Second title given the first document /512 | 309 | 313 | 327 |
| Answer given both documents /512 | 286 | 285 | 286 |
| Both supporting documents found /768 | 387 | 392 | 417 |
| Both found and answer correct, original /512 | 145 | 145 | 154 |
| Both found and answer correct, extra /256 | 71 | 75 | 83 |
| Grounded across both splits /768 | 216 | 220 | 237 |
| Two-search ownership /256 | 256 | 256 | 224 |
| Two-search museum city /256 | 88 | 34 | 93 |

We rescored each checkpoint on the same 800 questions. All three
reproduced their exact totals and all 400 both-correct outcomes.
Distill500 gained 104 answers and lost 79 relative to Contrast. The
3.125 percentage point lead has a paired 95% bootstrap interval of
-0.125 to +6.5 points. Against Evidence, it gained 116 and lost 65:
+6.375 points, interval +3.375 to +9.5. These intervals measure sample
variation, not training variance. The ARC-Easy result is mixed: 172 wins
and 157 losses against Contrast, 154 wins and 174 losses against Evidence.

The two-search score requires retrieving both supporting documents
and giving the correct answer. Compared with Contrast, 84 questions
changed to correct and 63 to incorrect. Of the 417 cases with both
documents found, 180 still failed the answer criterion. This measures
search over the local HotpotQA index, not live web search. On the
original 512 cases, predicting the next title improved while answering
with both documents supplied was essentially flat.

## Is the evidence there?

The strongest gain came from **checking a quote**, not asking the
model whether to answer. The confirmed rule requires the model to
choose the same sentence in three rotations and its short answer to
point uniquely to that sentence. The scorer checks the sentence, not
the correctness of the short answer. A pair passes when the rule selects
the correct sentence with support and makes no selection without it.
Both tests below supply the text. Neither involves live search.

| Matched test | Evidence | Distill500 |
|---|---:|---:|
| Trace: correct short answer /256 | 114 | 157 |
| Trace: explicit refusals when unsupported /256 | 0 | 0 |
| Confirmed pairs, connecting fact removed /128 | 6 | 79 |
| Confirmed pairs, terminal fact removed /128 | 17 | 72 |
| Confirmed false quotes on broken chains /256 | 27 | 3 |
| Short sentences: correct short answer /512 | 237 | 222 |
| Short sentences: explicit refusals when unsupported /512 | 182 | 19 |
| Short sentences: correct answer and explicit refusal /512 | 91 | 9 |
| Short sentences: correct numbered choice /512 | 391 | 412 |
| Short sentences: correct confirmed quote /512 | 229 | 256 |
| Short sentences: confirmed false quotes /512 | 51 | 70 |
| Short sentences: confirmed pairs /512 | 204 | 222 |

The [Trace diagnostic](trace-reader.md) excludes both retrieval splits.
Distill500 passed 151/256 confirmed pairs versus 23/256. Asking for
the short answer alone produced **zero explicit refusals** in the
unsupported half of this test. On the separate [Evidence
diagnostic](evidence-reader.md#what-the-new-test-measures), false
quotes increased on both human negatives (46 to 52) and deleted
sentences (5 to 18). On the fictional guides, the confirmed rule
quoted 47/48 missing cases, up from 12. Do not use this as an
unattended answer engine.

A next control would keep the total budget fixed and replace a portion
of the always-answerable FAQ rewrites with matched supported and
unsupported questions in the same style. The current run cannot
establish that the FAQs caused the refusal regression.

## Time and cost

We ordered a single non-attested Verda FIN-03 Spot node with eight B300s
for public data only. No private notes were used. Times start at the GPU
order except where noted. Training is part of the wall clock, not extra.

| Interval or milestone | Seconds |
|---|---:|
| Successful CPU staging order to GPU order | 286.54 |
| GPU reported running | 51.61 |
| Guest connection | 162.44 |
| First observed training step | 199.66 |
| Training loop only | 177.57 |
| Encrypted checkpoint ready | 380.24 |
| Verified Q8 on Mac | 418.37 |
| GPU deletion requested | 420.39 |
| All temporary resources confirmed gone | 547.67 |
| Successful CPU order to verified Q8 | 704.91 |
| First staging attempt to verified Q8 | 1,031.76 |

The GPU phase met the 450-second delivery limit but missed five minutes.
It took longer to reach step one than to train. Two earlier CPU-only
attempts failed on an order-response timeout and simultaneous SSH uploads.
Each was cleaned up before proceeding. The successful attempt reused a
single SSH connection and staged a hash-checked installer locally. Timings
exclude building the dataset and scoring. The GPU, staging CPUs, temporary
disks and keys were deleted; the pre-existing detached disk was untouched.

At $47.52/hour, GPU order through deletion request estimates to $5.55.
CPU staging at $0.096/hour across all attempts adds about $0.013 prorated.
The observed account balance fell $5.58 over the experiment. This is not
an itemized invoice. The difference can include other billing and rounding.

## Curriculum

| Material | Mindseed targets |
|---|---:|
| 573,599 complete tutorials | 245,000,000 |
| 485,404 complete FAQs | 230,000,000 |
| 164,309 source-selection exercises | 25,000,000 |
| Retained Trace lessons | 343,603,312 |
| Retained FineWeb-Edu background | 85,000,000 |
| Retained Cosmopedia background | 71,396,688 |
| **Total** | **1,000,000,000** |

[Public source pins](../data/distill500/sources.json) |
[Selection and rank hashes](../data/distill500/inputs.json)

## What was distilled

We used 60 previously unused shards of
[FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase/tree/78cf4a5ed0099214979c094c963e699c19163838)
from HuggingFaceFW, based on FineWeb-Edu. The teacher responses already
exist in the data, generated with SmolLM2-1.7B-Instruct. This is **text
distillation and selection**, not a new inference run, logit matching or
a claim of lossless compression. See the [dataset card and attribution](https://huggingface.co/datasets/HuggingFaceFW/finephrase/blob/78cf4a5ed0099214979c094c963e699c19163838/README.md)
(ODC-By for the database). Apache-2.0 covers Mindseed code, not
third-party data. We do not publish raw documents or weights.

The 4,014,000 input rows had 4,014,000 distinct source IDs. Summing
their supplied `token_count` fields gives 4,131,634,853 source tokens.
This counts the candidate pool. The parent rows of the 1,223,312
selected lessons account for 1,290,359,819 of those source tokens.
The student uses its own tokenizer. Counts include record
boundaries and prompts, not framing lengths or padding. No compression
ratio here is a measured training speedup or quality gain.

## Selection

* Reject incomplete generations, format failures, obvious web clutter,
  excessive repeated four-word sequences, and low source vocabulary overlap.
  Screen years, prices, percentages and multi-digit quantities against
  the parent. Penalize other novel numbers; list numbering is not a fact.
  These checks cannot catch reversed claims or all invented quantities.
* Screen against SQuAD development, ARC-Easy test and HotpotQA validation
  questions using normalized word overlap. This cannot detect paraphrases.
* Rank surviving complete rewrites by source education score, support
  from the parent, and explanatory structure. Give bounded credit for
  distinct explanatory and science terms; penalize formatting noise.
  This is an English educational bias, not a general measure of truth.
* For the separate source-selection tasks, use a teacher FAQ question
  and mine a sentence from the original page. Require shared question
  and answer terms plus a shared four-word answer phrase. Include two
  weaker matches from that page. Train the selector on the position,
  not the synthetic answer. These are weak labels, not human annotations.
  A useful question may survive even when the full rewrite fails.
* Exclude matching first 32 token IDs from the prior pack, including
  the removed background. Also deduplicate new items by parent ID,
  normalized parent, normalized opening and unweighted token prefix.
  Limit each hostname (ignoring www.) to 250,000 targets. Reserve
  candidates for the exact-budget tail, so cap and exclusion counts
  can include a few candidates not finally packed.
* Keep each new record intact within a 1,024-token context. Use the
  existing training schedule. Only a deterministic subset of the new
  position labels gets extra weight. The retained background is chosen
  from Trace documents of at most 1,024 tokens, then streamed to fill
  gaps around the intact lessons.

After filtering, there were 290,988,593 tutorial and 270,845,496 FAQ
targets before ranking. The mean fraction of distinct long words in
the rewrite also found in its parent rose from 58.3% to 60.0% for
tutorials and 57.3% to 58.5% for FAQs. This measures a selection
criterion, not factual accuracy. The separate selection exercise pool
had 70,459,721 targets before eliminating reused parents and ranking.
The final billion contains 976,563 distinct target windows.

## Rebuild

Use a new local directory with at least 30 GiB free and Python 3.12+
with the training and curation dependencies and pyahocorasick. Start
from the [Trace prerequisites](trace-reader.md#reproduce), with its
generated sections in `$CACHE/trace-reader`. The first command downloads
about 16.3 GB of public text pairs. The remaining commands work offline.

```bash
D="$CACHE/distill500"
python scripts/fetch_distill500.py "$D/source"
python scripts/distill500.py "$CACHE" "$ARC" "$D"
python scripts/distill_cards.py "$CACHE" "$ARC" "$D"
python scripts/assemble_distill500.py "$CACHE" "$D" "$D/build"
python scripts/read_distill500.py "$D/build" --lesson 0
python scripts/read_distill500.py "$D/build" --export "$D/mindseed-distill500.jsonl.zst"
```

The export is decoded student text, not a verbatim source archive.
Each JSON line has the lesson type, source shard, zero-based parquet
row, target count and text. The companion `sources.bin` stores each
source file digest and little-endian uint32 row in lesson order.
The hashes let another builder verify the selection without publishing it.

The public worker used `scripts/public_boot.py --format-trial format-distill500`.
Use the [six Contrast scorers](contrast-reader.md#reproduce), the
[Evidence test](evidence-reader.md#reproduce) and the
[Trace test](trace-reader.md#reproduce) with the verified receipt.
In the results, `reading_questions` stores two labels per passage, in
`reader_exam.paired_sample(..., holdout=True)` order: 1 correct,
a incorrect refusal, 0 other error. For each baseline, subtract its
correct count from Distill500's for each passage. With a fresh NumPy
`default_rng(42)`, sample these differences with replacement in a
10,000 by 400 array. Multiply row means by 50 and take the 2.5th and
97.5th percentiles. Resampling each passage together keeps related
questions paired.
