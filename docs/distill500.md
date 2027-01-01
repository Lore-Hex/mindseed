# Distill500: half a billion new training targets

We replaced half the [Trace](trace-reader.md) curriculum while keeping
MS-100M at one billion targets. This is a local dataset build. The
filter scores are not reading or reasoning accuracy.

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

For an eventual matched comparison, use a fresh MS-100M run with the
same optimizer, seed, tokenizer and schedule. Compare the 800 reading
questions, ARC-Easy, both retrieval splits (768 questions combined),
and paired missing-link and missing-terminal diagnostics. Check
wrong refusals alongside correct ones. Do not infer an improvement
from screening or pretraining loss alone.
