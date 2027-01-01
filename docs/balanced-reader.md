# MS-100M: reading and science at one billion tokens

**Reading reached 335/800 (41.9%) and ARC-Easy reached 850/2,365 (35.9%).** Balanced beat the previous 1B reading leader on both measures in this run. It missed the best prior 1B science score by 11 questions. Receipt extraction on unfamiliar layouts got worse. The verified model arrived in **6m27s from GPU order**, not under five minutes.

[Results, correctness bits and timings](../data/balanced-reader/results.json) | [Training manifest](../data/balanced-reader/inputs.json) | [Builder](../scripts/balanced_reader.py) | [Prior comparison](published-billion.md)

## Scores

All three models started from scratch with the same parameter count and 1B targets. Reading scores count exact answers to two independent questions per passage. The paired score counts passages with both answers correct.

| Recipe | Reading /800 | Token F1 | Paired /400 | ARC-Easy /2365 | Number edits /80 | Receipts /512 | New layouts /512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior science control | 291 | 44.60% | 56 | 861 | 54 | 34 | 10 |
| SYNTH | 315 | 48.13% | 68 | 818 | 48 | 62 | 27 |
| Balanced | 335 | 51.27% | 75 | 850 | 60 | 92 | 2 |

* On the 800 answerable questions, incorrect abstentions rose from 64 to 87 versus SYNTH. Balanced nevertheless got 20 more answers right. On 224 unanswerable questions, correct abstentions rose from 56 to 69.
* On [number edits](published-billion.md#what-changed), Balanced got both versions right in 60 pairs, 12 more than SYNTH. It got 64 originals and 60 modified passages right. This checks responses to changed numbers in text, not model weight editing.
* For [receipts](../scripts/score_reading_billion.py), each case asks for the amount paid and the amount still due. Both must be right. The familiar test improved from 62 to 92 cases. On four unfamiliar layouts with different question wording and amounts, the score dropped from 27 to **2**. Balanced returned the same number for two distinct fields in 257 of those 512 cases. Do not rely on this model to read arbitrary receipts.

Compared with SYNTH, 34 reading pairs became fully correct and 27 went the other way. ARC-Easy gained 175 answers and lost 143. Number edits gained 16 pairs and lost 4. Two-sided exact sign tests on discordant outcomes give p=0.443, 0.082 and 0.012 respectively. The first test is for fully correct pairs, not the 800 individual answers. These are unadjusted, exploratory results on reused benchmarks with one seed. The score gains do not establish a reliable improvement across runs.

## Receipt wording check

We followed up on the transfer regression by holding the numbers fixed. Both cached models saw the same 64 pairs of amounts, each with the paid and due amounts swapped, in four layouts. Each cell counts fully correct receipts out of 512. The original-layout column here uses the **transfer** amounts, unlike the main familiar test.

| Model | Original layout and questions | Only questions changed | Only layout changed | Both changed |
|---|---:|---:|---:|---:|
| SYNTH | 47 | 25 | 9 | 27 |
| Balanced | 78 | 10 | 31 | 2 |

Changing "How much did the customer pay?" and "How much is still owed?" to "What sum has been paid so far?" and "What sum is left to pay?" hurt Balanced on both sets of layouts. The direction is not uniform for SYNTH. This is an exploratory comparison of two phrasings, not a general measure of language understanding. A next test would vary the wording of questions about the same fields during pretraining, then score unseen phrasings and layouts without increasing token count.

[Matched probe](../scripts/receipt_crossover.py) | [Per-question correctness](../data/balanced-reader/receipt-crossover.json). To repeat locally, run `python scripts/receipt_crossover.py CACHE SYNTH_RECEIPT BALANCED_RECEIPT OUTPUT` with the same cached models and a new output path. The script checks both model hashes and requires the original transfer correctness bits to match.

## Completed run

Revision `8a57c5c5cb50b35b0e2fe1e8b921d529d401630e`. One public-data-only, non-attested Verda FIN-03 eight-B300 Spot node. The 600 s order cap applied only to this comparison; the cleanup guard was set to 570 s. The other attempts below had 450 s caps. All times are wall clock except the rate calculation.

| Measurement | Seconds |
|---|---:|
| Fresh disk staging to GPU order | 168.07 |
| GPU order to first observed step | 186.66 |
| Training loop, 7,630 steps at 5.61M targets/s | 178.30 |
| GPU order to encrypted checkpoint | 366.69 |
| Return and local verification | 20.14 |
| GPU order to verified local Q8_0 cache | 386.83 |
| Fresh disk start to verified local cache | 554.90 |

Times overlap. In particular, the training loop is included in the order-to-cache measurement. Provisioning began after 4.06 s, Verda reported running after 36.82 s, and the guest was reachable at 146.81 s. Unlike the two slow Finland starts, the queue was short. The successful run would have fit the old deadline on this placement. Local scoring was separate.

With a prepared disk, the five-minute target still needs 86.83 s less elapsed time. At the measured training and return speeds only about 102 s remain for provisioning, startup and export. The guest alone took longer than that to become reachable. Reusing a disk eliminates the 168 s preparation step but cannot by itself close the remaining gap.

Deletion was requested 388.59 s after GPU order, approximately $5.13 at $47.52/hour. The CPU staging instance was under one cent at $0.096/hour. Estimates exclude storage, network, rounding and teardown; they are not a settled invoice. The VM, test disk and SSH key were confirmed gone. The verified model stays local.

## Targets

The [SYNTH run](published-billion.md) answered 315/800 reading questions correctly (39.375%, displayed as 39.4%) and scored 818/2,365 on ARC-Easy (34.59%). A win requires at least 316 reading answers and at least 818 science answers on the same items. Also compare against the [stronger science control](reading-billion.md), which scored 861/2,365 (36.41%) and 291/800. Report exact answers, both questions correct per passage, false abstentions, and token F1. Loss on the training stream does not count as a benchmark.

The time target is under 300 seconds from ordering a fresh eight-B300 Spot node with a prepared disk to verifying the encrypted return in the local cache. Report disk preparation separately and include it for a completely cold launch. Never substitute the training loop duration for end-to-end time.

## Earlier Finland attempts

[Attempt timings and diagnostics](../data/balanced-reader/finland.json).

Public data only, non-attested Verda Spot, revision `587ff65e0064be309990dae3163e6a83e58b1a46`. Each used a new boot disk and recipient. Times are seconds. Staging ends at verified disk detachment; every subsequent column starts at GPU order.

| Attempt | CPU staging | Provisioning began | VM running | SSH ready | First step observed | Delete requested |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 147.20 | 126.22 | 158.94 | 268.71 | 309.15 | 333.00 |
| 2 | 190.66 | 4.36 | 39.59 | 148.58 | none | 275.29 |

1. The first update arrived after the five-minute goal. Step 750 was observed at 327.09 s. At that pace the remaining 6,880 steps alone would have taken about 165 s, exceeding the 450 s cap even before export and download. Stopped early. No partial checkpoint was evaluated.
2. Only seven B300s were visible. The NVIDIA driver reported a GSP firmware initialization failure on PCI device `0000:3a:00.0` (WPR2 already up). The worker did not start training on a partial node. Stopped after checking the driver log. The public worker now reports inventory and CUDA readiness transitions without device identifiers.

At $47.52/hour for the node, time from order to deletion request estimates $4.40 and $3.63, respectively. CPU time at $0.096/hour adds less than one cent combined. These are not invoices and exclude storage, networking, rounding and any billed teardown. Both test instances, boot disks and temporary SSH keys were confirmed gone; an unrelated detached disk was untouched.

## US Southwest retry

[Attempt timings](../data/balanced-reader/us-southwest.json). Same training data and benchmark criteria, revision `fb868d71f89d4693a9c8921eb391829354c31c1d`. A Spot CPU staged and detached the disk in 144.77 s. At 166.70 s from GPU order the eight-B300 Spot request was still queued. We cancelled it before provisioning. Even the faster Finland boot (about 144 s from provisioning to SSH), plus the previous 1B training time (178 s), would have needed more than the 283 s remaining, without allowing for export or transfer. This is a projection, not a measured US boot time.

The catalog quoted $41.98/hour; the order reported $41.984/hour. Order through cancellation at that rate is about $1.94, not a settled invoice. The test VM, disk and key were confirmed gone. An availability response alone does not guarantee a start within the deadline. No partial result is included in the benchmark.

## Finland repeat

[Timing record](../data/balanced-reader/finland-repeat.json), revision `10e79fff8f2757c971715455c4787177004cb587`. Same public, non-attested 8xB300 Spot setup and pinned 1B mix. Disk staging finished at 163.14 s, and the GPU order followed at 165.64 s. Relative to that order:

| Provisioning began | Running | SSH ready | Step 1 | Step 750 | Delete requested |
|---:|---:|---:|---:|---:|---:|
| 125.10 s | 158.03 s | 267.99 s | 307.74 s | 324.10 s | 326.69 s |

All eight B300s initialized. The delay was not a repeat of the seven-device failure. Provisioning to SSH took 142.89 s, versus 142.49 s in the first Finland attempt. Both waited about 125 s before provisioning even began. The other 1B trials on this hardware returned the first verified model in [403 s with a short queue](published-billion.md#time-and-cost).

At the observed step 1 to step 750 pace, the remaining 6,880 steps projected to finish at 474 s from order, before export and transfer. Polling makes this an estimate. We stopped early because even that projection exceeded the 450 s limit. No checkpoint or quality result. The GPU order interval at $47.52/hour estimates $4.31; CPU time was under one cent. The test VM, disk and temporary key were confirmed gone.

For a future **latency** trial, a 125 s queue already exceeds the margin: training alone took about 178 s on previous complete runs, leaving only 122 s for queue, boot, setup and verified transfer combined under the five-minute goal. For a **quality** comparison, measure cold time separately even if the run has a longer deadline.

## What changed

* Keep the complete [Dense Reader](../data/published-billion/dense-candidate.json) set (142,857,142 targets), with the previous 46.63M real QA targets plus 96.23M filtered FinePhrase FAQ and tutorial targets.
* Keep all 57,193,690 [SYNTH targets](../data/published-billion/inputs.json) used in the 315/800 reading run. Source passage, question and final answer only.
* Add 14,477 DROP and 50,037 HotpotQA training examples (31,466,991 targets). Reuse the pinned source order and held-out overlap exclusions. Reject records already consumed, repeated normalized questions in this source pass, yes/no, long answers and answer strings not present in the decoded passage or already in the question.
* Mix in 425,000,000 FineWeb-Edu and 343,482,177 Cosmopedia v2 targets. Start with the [held-out-filtered streams](../scripts/fresh_text.py). Rank complete 160-2,048 token documents by capped coverage of science and explanatory vocabulary, penalize markup and repetition, add deterministic sampling variation and reject repeated 40-token leads. Retain entire documents in the stream; long prose can span windows. Vocabulary coverage is not a factuality or reasoning check.
* Preserve complete exercises within one context. Put about 45% of the marked answer targets in the first 60% of the run and the rest in the last 40%. No separate fine-tuning. There are 1,267,576 answer targets with 32x gradient weight; the budget counts each token once. Distinct window hashes do not imply unique facts.

As a selection check, sample 50,000 complete documents of eligible length without replacement from each input and selected stream (NumPy default RNG reinitialized with seed 7717 per stream). Count documents with at least three distinct single-token science anchors present. FineWeb-Edu: 17,779 before vs 33,761 selected; Cosmopedia: 22,391 vs 34,416. This measures the filter's intended bias using its own vocabulary, not an independent measure of quality.

## Comparison

One seed (42), 99,307,776 parameters, 8,192-token vocabulary, 1,024-token context, 7,630 updates, AdamW, pinned 12-head QK and loss kernels, Q8_0 export. We used the same scorer as [the preceding one-billion-token experiments](published-billion.md). The tests have been used for model development, so these are not blind generalization estimates. The recipe changes several things at once; don't attribute the result to a single source or to the schedule alone.

## Rebuild

Use the environment from [the earlier reproduction steps](published-billion.md#reproduction), including the pinned tokenizer, development data, ARC-Easy test parquet for exclusion, and original training shards. TEXT contains the two fresh token streams; MIXED contains the packed WSP100 QA files. PUBLISHED contains the previous SYNTH output and the dense candidate under `dense/`. ORIGINAL is the pinned reasoning source directory. OUT should be a new, empty directory.

```bash
for step in qa select assemble; do
  python scripts/balanced_reader.py "$step" "$TEXT" "$MIXED" "$PUBLISHED" "$ORIGINAL" "$DEV" "$ARC" "$OUT" || exit 1
done
```

Check [the input manifest](../data/balanced-reader/inputs.json), then use the unpacked `format-balanced1b` files as `cache-format-balanced1b` on the isolated public benchmark worker. Run `scripts/public_boot.py --format-trial format-balanced1b` with the pinned kernels and a fresh recipient. Evaluate the verified return locally via `scripts/score_reading_billion.py` with its receipt, the local cache, ARC file and a new output path. No weights or raw training documents are published.
