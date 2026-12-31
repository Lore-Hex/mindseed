# MS-100M: better source text at a fixed billion tokens

**Best reading score: 315/800, up from 291/800.** Adding SYNTH examples produced the highest exact reading and token F1 scores, but science and edited numbers still favor the earlier control. Keep the control for general use. This is not evidence for a sevenfold improvement in token efficiency.

[Aggregate inputs and pins](../data/published-billion/inputs.json) · [Scores, correctness bits and timings](../data/published-billion/results.json) · [Prior controls](../data/reading-billion/results.json)

| Recipe | Reading /800 | Token F1 | Both /400 | ARC-Easy /2365 | Number edits /80 | Receipts /512 | New layouts /512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior control 1B | 291 | 44.60% | 56 | 861 | 54 | 34 | 10 |
| Original | 261 | 40.65% | 43 | 825 | 43 | 21 | 7 |
| Rewrite | 291 | 45.19% | 64 | 841 | 45 | 73 | 30 |
| SYNTH | 315 | 48.13% | 68 | 818 | 48 | 62 | 27 |
| Prior Restarts 2B | 377 | 56.38% | 93 | 925 | n/a | 20 | 19 |

Both means two independent questions on a passage answered correctly. Number edits, receipts and new layouts also require both answers. See [probe definitions](reading-billion.md#evaluation). Paired exact answers by themselves can obscure how often a model gives up: false abstentions on 800 answerable questions fell from 111 to 88 to 64 across the three runs, while correct abstentions on the separate 224 unanswerable questions also fell from 64 to 56 to 56. More willingness to answer is part of the observed difference.

For Rewrite vs Original, 36 reading pairs became fully correct and 15 went the other way. Science gained 180 and lost 164, and the numeric probe gained 9 and lost 7. Two-sided exact paired sign tests on discordant items give p=0.0046, 0.42 and 0.80 respectively. These are exploratory, unadjusted comparisons within one training seed, not uncertainty estimates over fresh runs. The comparison with the old control is weaker evidence: QA quantity and the background distribution changed too. Moving from Rewrite to SYNTH added 27 fully correct reading pairs but lost 23 (p=0.67). Replicate before treating the last four pairs as a reliable improvement.

## Time and cost

Training commit: `3a5ea222036ff4c71da03e3cb17838ff9c98d8d4`. One non-attested Verda 8xB300 Spot node, public data only. Three separate processes with separate encrypted returns. We verified each local model and ran the scorer on the Mac.

| Recipe | Training (s) | Process incl. setup/export (s) | Cumulative order to verified cache (s) |
|---|---:|---:|---:|
| Original | 177.93 | 225.77 | 403.34 |
| Rewrite | 178.13 | 211.86 | 609.78 |
| SYNTH | 178.12 | 211.36 | 820.56 |

Only the first recipe measures cold start. It missed five minutes by 103 seconds. Training took 178 seconds, but the first process began roughly 140 seconds after GPU order. Later jobs overlap the preceding download, so do not interpret cumulative timestamps as per-run latency. Staging beforehand took an additional 182 seconds to build and detach a fresh disk on CPU.

The requested GPU interval through the deletion request was 822.68 seconds, about $10.86 at the quoted $47.52/hour for the whole comparison. CPU staging was under one cent at its compute rate. These are elapsed-time estimates, not invoices; they exclude storage, provider rounding, network and any billable teardown.

## What changed

Three independent starts, seed 42, 99,307,776 parameters, 8,192-token vocabulary, 1,024-token context, 7,630 optimizer steps, Q8_0 export. All have 1,000,000,000 valid targets and 976,563 distinct target windows, not one billion unique words. Decoding all 24 partitions verifies the same valid lengths and the same 912,116 answer-weighted targets (32x) in the same positions. No hand-written exercises or fine-tuning.

* **Original**: 46,627,038 public reading tokens (SQuAD train, ROPES, DROP, HotpotQA), 733,372,962 Cosmopedia v2, and 220,000,000 source tokens from the [FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase) pairs.
* **Rewrite**: change only those 220M source tokens to FAQ/tutorial rewrites from the same 522,145 parents, matching each pair's budget. This tests substitution at fixed length, not lossy compression of a larger corpus. The shorter side and context limit dictate the cutoff on both sides. A diagnostic sampling every tenth EOS (52,215 samples) found conventional sentence punctuation at 27.3% of original endings and 61.3% of rewrite endings. This is a noisy proxy for clipping; the comparison does not isolate writing style from completeness.
* **SYNTH**: start with Rewrite, replace 57,193,690 ordinary Cosmopedia targets with 106,541 complete source/question/final-answer examples from [SYNTH](https://huggingface.co/datasets/SYNTH-Initiative/SYNTH) shard 001. No draft reasoning. Of these tokens, 53,335,608 were labeled memorization and 624,350 retrieval. This tests that shard, not a balanced retrieval curriculum.

Only compare Original vs Rewrite and Rewrite vs SYNTH for single changes. The earlier [control](reading-billion.md) had different QA exposure and other material. Each result is one seed. Repeated development-set use and overlap checks that catch literal strings but not paraphrases limit generalization claims.

The reading and ARC-Easy tests are unchanged. A separate exploratory check asks the same question about 80 original passages and 80 single-digit edits, disjoint from both paired reading samples. It requires an unambiguous literal integer answer and scores both versions by normalized exact match. Edited statements may be untrue in the real world. This probes whether the model follows the given text, not factual knowledge. The pairs and eligibility rules were set before scoring the new models.

## A lower-cost efficiency test

[Dense Reader](../scripts/dense_reader.py) has now been [trained and compared against two controls](short-reader.md) at one seventh of the budget. It holds the four QA streams fixed (151,798 records), then adds 101,800 FAQs and 112,833 tutorials chosen from previously pinned FinePhrase shards, with no synthetic drafts or model downloads. It uses one pass, complete responses, checks for repeated four-word sequences, a minimum degree of source vocabulary overlap, and simple checks against newly introduced years, percentages and prices. These are screening heuristics, not factual verification. We checked all 366,431 record digests were distinct, BOS/EOS intact, lengths at most 1,024, and 912,116 marked answer targets were retained. [Aggregate manifest](../data/published-billion/dense-candidate.json).

142,857,142 training targets are just under one seventh of the 1B baseline. Compare with a correspondingly shortened learning-rate schedule, a same-length random control and evaluation on new passages before claiming a gain. Keeping all reading examples means this tests **removing background tokens for these tasks**, not a general compression factor. A claim that 1B matches 7B would still require a 7B baseline. [BeyondWeb](https://arxiv.org/pdf/2508.10975#page=6) compared against RedPajama and reported a smaller gain against Nemotron-Synth; neither comparison establishes a multiplier here.

## Reproduction

Use Python 3.12, the training and curation extras and pyahocorasick. Start with the [earlier preparation](reading-billion.md#rebuild) and the same ARC-Easy test file. CACHE includes the pinned tokenizer, development set and first Cosmopedia shard. TEXT and MIXED point to the fresh text and packed WSP100 source directories. PAIRS contains the two matched token streams and the pinned SYNTH parquet. OUT is a new empty directory. The rank archives are sequential XOR deltas after the first run. Verification does not require a GPU.

```bash
python scripts/published_billion.py prepare "$OUT" "$CACHE" "$TEXT" "$MIXED" "$PAIRS" "$ARC"
python scripts/published_billion.py build "$OUT" "$CACHE" "$TEXT" "$MIXED" "$PAIRS" "$ARC"
python scripts/published_billion.py verify "$OUT"
python scripts/published_billion.py unpack "$OUT"
python scripts/dense_reader.py "$MIXED" "$CACHE/reasoning" "$CACHE/format200" "$CACHE/dev-v2.0.json" "$ARC" "$OUT/dense"
```

Stage the three unpacked directories as `cache-<recipe>` with the pinned 12-head kernels and separate public recipients. Use `scripts/public_boot.py --published-billion` only in the isolated public benchmark service. Use [the local scorer](../scripts/score_reading_billion.py) with the verified receipt, cache directory, ARC test parquet and new output path. The smaller candidate uses length-prefixed little-endian uint16 records. Lengths are not targets; token IDs with bit 13 set are answer targets. Only the pinned [short public benchmark](short-reader.md) consumes this candidate, not the hosted private worker. No weights, dataset text or keys are included.
