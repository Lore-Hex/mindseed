# MS-100M at one seventh of a billion tokens

**No, this recipe did not match 1B-token quality.** A verified model arrived in under five minutes from a preloaded disk, but it answered 93/800 reading questions correctly versus 291 for the previous 1B control. Keep the billion-token training target for now.

[Scores and per-item outcomes](../data/short-reader/results.json) | [1B baselines](published-billion.md) | [Training inputs](../data/short-reader/inputs.json)

| Recipe | Reading /800 | F1 | Both /400 | ARC-Easy /2365 | Number edits /80 | False refusals /800 | Correct abstentions /224 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 93 | 15.70% | 6 | 663 | 16 | 326 | 113 |
| Prose | 88 | 15.80% | 7 | 635 | 22 | 200 | 92 |
| Random | 23 | 7.38% | 0 | 682 | 12 | 226 | 78 |
| Previous 1B control | 291 | 44.60% | 56 | 861 | 54 | 102 | 57 |
| Previous 1B SYNTH | 315 | 48.13% | 68 | 818 | 48 | 64 | 56 |

**What helped?** Both short recipes with concentrated reading supervision beat a random sample on reading. Dense got 4.04 times as many exact answers as Random, but Prose got 3.83 times as many. Neither ratio measures training efficiency. With QA exposure and positions fixed, filtered lessons added just five correct answers compared with ordinary prose and did not raise F1. The comparison to Random also changes packing, task distribution and answer positions. It cannot isolate any one of those factors.

**Failure mode.** Dense answered "not stated" on 326 answerable questions. Among the other 474 it was right 19.6% of the time, versus 41.7% for the old control among 698 attempts. It never got both fields right in 512 receipt cases or 512 new-layout cases. Removing abstentions alone would not establish useful comprehension. Random had the highest short-run science score, but all three trailed the 1B models. These are single-seed results.

## Time and cost

Public data only, one non-attested Verda 8xB300 Spot node, training revision `cd1772ab7ec826f034148cb5a4ab534cfcbd9c16`. Each encrypted return was verified before local scoring on the Mac. No TEE or private-data claim is made.

| Recipe | Training (s) | Process incl. setup/export (s) | Cumulative GPU order to local cache (s) |
|---|---:|---:|---:|
| Dense | 27.51 | 74.99 | 251.96 |
| Prose | 27.61 | 61.62 | 315.81 |
| Random | 27.60 | 61.47 | 360.67 |

Cold start is measured only for Dense. Its loop was 6.47x faster than the 177.93-second original-text 1B run, but order-to-cache latency improved only 1.60x (403.34 to 251.96 seconds). GPU provisioning, initialization, export and download account for most elapsed time. Preparing and detaching a fresh disk beforehand took 109.03 seconds on CPU. Including that preparation and handoff, CPU order to first verified cache was about 364 seconds. Later processes overlapped earlier downloads, so their cumulative timestamps are not independent cold starts.

Deletion was requested 362.42 seconds after GPU order. At $47.52/hour the elapsed-time estimate is **$4.78 for the three runs together**. CPU staging compute was under a cent. This is not a settled invoice and excludes any storage, network or billable teardown. The cleanup guard verified removal of the CPU and GPU instances, temporary disk and SSH key, retaining the pre-existing detached disk.

## Design

All three runs use the same seed (42), 99,307,776-parameter decoder, 8,192-token tokenizer, 1,024-token context, 32x short-answer weight, 8xB300 batch shape and Q8_0 export as the previous [1B experiments](published-billion.md). The learning rate warms up and decays across the full 1,093 updates; none of these runs is an early stop or a continuation. Each starts with fresh parameters and optimizer state.

There are 142,857,142 valid training targets per run. All 139,868 nonempty windows in each run have distinct hashes. The distributed worker checks the same per-step token count digest for all three and corrects gradient scaling for padding. We verified all 24 partition hashes before training.

* **Dense**: the [candidate](../data/published-billion/dense-candidate.json) prepared before the experiment. It contains 46,627,038 real reading-task targets (SQuAD training, DROP, HotpotQA and ROPES), 48,115,052 filtered FinePhrase FAQ targets and 48,115,052 filtered tutorial targets. Records are packed longest-first into the remaining space in each window and shuffled. No record is cut.
* **Prose**: identical QA documents and 912,116 marked answer targets at exactly the same positions. Replace each lesson with an equal-length slice of the already filtered Cosmopedia v2 stream. This compares complete filtered lessons against ordinary textbook slices, not the filtering heuristic in isolation: source, topic, formatting and clipping also differ.
* **Random**: sample windows without replacement from the previous 1B control (first half of the pinned Restarts stream), seed 2718. Apply the same window lengths, truncating some windows. Its 998,046 marked tokens include other tasks such as tool use. This is a broad same-budget control, not a QA-matched one.

The primary evaluation is unchanged: 800 greedy answers on 400 held-out SQuAD development passages and 2,365 ARC-Easy science questions. Both-correct reading requires answering two different questions on the same passage. Number edits require both the original and modified answer on 80 additional passages. The receipt and new-layout probes are synthetic diagnostics, not independent real-world receipts. See [evaluation details](reading-billion.md#evaluation).

A short run can retain every QA example while cutting background prose. Even matching one score would not demonstrate a general sevenfold speedup or that 1B is equivalent to 7B. Each recipe has only one training seed, and these development sets have been used repeatedly.

## Reproduce

Use the same Python 3.12 environment and cached public inputs as [the previous run](published-billion.md#reproduction). DENSE is the directory with the candidate records, TEXT contains the verified Cosmopedia v2 stream and RESTARTS the original packed 2B ranks. Use a fresh output directory.

```bash
python scripts/short_reader.py "$DENSE" "$TEXT" "$RESTARTS" "$OUT"
```

Compare [input hashes](../data/short-reader/inputs.json) before using the unpacked rank files. The compressed files are transport deltas in Dense, Prose, Random order. Use `scripts/public_boot.py --short-reader` on an isolated public benchmark worker with separate recipients and the pinned 12-head kernels. Use `scripts/score_reading_billion.py` with each verified local receipt, cache, ARC file and a new result path. Neither the private slot nor hosted production recipes have changed. Only aggregate metrics, correctness bits, input hashes and code are published; the models remain local.
