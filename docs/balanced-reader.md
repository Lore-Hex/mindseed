# MS-100M: reading and science at one billion tokens

**The corpus is ready. None of four attempts produced a model to score.** These are infrastructure results, not evidence for or against the curriculum.

[Training manifest](../data/balanced-reader/inputs.json) | [Attempt timings and diagnostics](../data/balanced-reader/finland.json) | [Builder](../scripts/balanced_reader.py)

## Targets

The [SYNTH run](published-billion.md) answered 315/800 reading questions correctly (39.375%, displayed as 39.4%) and scored 818/2,365 on ARC-Easy (34.59%). A win requires at least 316 reading answers and at least 818 science answers on the same items. Also compare against the [stronger science control](reading-billion.md), which scored 861/2,365 (36.41%) and 291/800. Report exact answers, both questions correct per passage, false abstentions, and token F1. Loss on the training stream does not count as a benchmark.

The time target is under 300 seconds from ordering a fresh eight-B300 Spot node with a prepared disk to verifying the encrypted return in the local cache. Report disk preparation separately and include it for a completely cold launch. Never substitute the training loop duration for end-to-end time.

## Finland attempts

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

Planned run: one seed (42), 99,307,776 parameters, 8,192-token vocabulary, 1,024-token context, 7,630 updates, AdamW, pinned 12-head QK and loss kernels, Q8_0 export. Use the same scorer as [the preceding one-billion-token experiments](published-billion.md). The tests have been used for model development, so these are not blind generalization estimates. The recipe changes several things at once; don't attribute the result to a single source or to the schedule alone.

## Rebuild

Use the environment from [the earlier reproduction steps](published-billion.md#reproduction), including the pinned tokenizer, development data, ARC-Easy test parquet for exclusion, and original training shards. TEXT contains the two fresh token streams; MIXED contains the packed WSP100 QA files. PUBLISHED contains the previous SYNTH output and the dense candidate under `dense/`. ORIGINAL is the pinned reasoning source directory. OUT should be a new, empty directory.

```bash
for step in qa select assemble; do
  python scripts/balanced_reader.py "$step" "$TEXT" "$MIXED" "$PUBLISHED" "$ORIGINAL" "$DEV" "$ARC" "$OUT" || exit 1
done
```

Check [the input manifest](../data/balanced-reader/inputs.json), then use the unpacked `format-balanced1b` files as `cache-format-balanced1b` on the isolated public benchmark worker. Run `scripts/public_boot.py --format-trial format-balanced1b` with the pinned kernels and a fresh recipient. Evaluate the verified return locally via `scripts/score_reading_billion.py` with its receipt, the local cache, ARC file and a new output path. No weights or raw training documents are published.
