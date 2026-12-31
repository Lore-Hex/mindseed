# MS-100M: one billion training targets

Compare three complete runs from seed 42, not intermediate checkpoints of a two-billion-token schedule. This is a public-corpus experiment on a non-attested node, not a private compile. Weights stay off GitHub. The online serving code and private guest are unchanged.

Follow-up: [matched 1B runs with the same answer supervision](published-billion.md)
compare source excerpts, rewrites and a published synthetic dataset.

## Results

The original recipe wins reading and science. The fully rewritten recipe is not recommended. This does **not** show that bulk web text is necessary: the textbook model lost the natural QA examples and trained on many repetitive exercises. The next clean test is to keep the control QA, answer weights, and other tasks fixed and replace only web exposition with off-the-shelf lessons. See the [input counts and hashes](../data/reading-billion/inputs.json) and [scores, per-item bits and timing](../data/reading-billion/results.json).

| MS-100M | Reading /800 | Contains answer /800 | Token F1 | Both /400 | ARC-Easy /2365 | Receipt pairs /512 | New layouts /512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control 1B | 291 | 322 | 44.60% | 56 | 861 | 34 | 10 |
| Hybrid 1B | 235 | 265 | 37.13% | 38 | 825 | 13 | 43 |
| Textbook 1B | 19 | 87 | 9.16% | 0 | 788 | 31 | 5 |
| Restarts 2B, previous | 377 | 416 | 56.38% | 93 | 925 | 20 | 19 |

Post-hoc checks: containment credits any contiguous normalized reference in the same 16-token greedy answer, even if surrounded by incorrect material. It is an upper bound on literal matches, not semantic grading. Token F1 is the best reference overlap per question. A second check holds amount and order fixed and switches labels from "payment received / unpaid amount" to "paid / balance due". Using the same natural questions, hybrid drops from 128/128 both-correct to 28/128, textbook from 14/128 to 0/128. Both score 128/128 with training-style questions and familiar labels. These diagnostics vary amounts, not 128 independent tasks.

Training revision: `1954fcbd5391e051fa3ef040311bd217e2c83da8`. One 8xB300 Spot order, three separate training processes. GPU order to first verified local cache: 405.59 s. The later returns are at 607.03 and 822.69 s **cumulative**, not independent cold starts. Each training loop took 177.92, 178.20 and 178.17 seconds respectively. Cold setup did not meet five minutes. GPU deletion requested at 824.43 s. At the quoted $47.52/hour that interval costs about $10.88, plus roughly $0.01 staging CPU. Not an itemized invoice; storage and billing adjustments are excluded. No private input or remote persistent checkpoint.

## Pretraining

Each run initializes a fresh 99,307,776-parameter decoder, 8,192-token vocabulary, 1,024-token context, and AdamW optimizer. The learning rate warms up over 5% of 7,630 steps and decays to about 0.00006. Only valid targets count. Each experiment has 976,563 distinct target windows after stripping answer markers. This does not imply semantic uniqueness.

| Source (millions of targets, rounded) | Hybrid | Textbook |
|---|---:|---:|
| Original passages paired with FinePhrase rewrites | 220 | 0 |
| FinePhrase FAQ and tutorial rewrites | 0 | 220 |
| Cosmopedia v2 lessons | 250 | 250 |
| Passage questions derived from Cosmopedia | 133.37 | 180 |
| SQuAD train, ROPES, DROP and HotpotQA | 46.63 | 0 |
| Extract and transform text from Cosmopedia | 80 | 80 |
| Two questions about one fictional document | 80 | 80 |
| Same question about two altered documents | 90 | 90 |
| Schema lookups and short code outputs | 100 | 100 |

- **Control:** the complete first billion targets from [Restarts](../data/wsp100/restarts), with its original 32x answer weighting. Training stops after a full 1B schedule, not at the midpoint of a 2B schedule.
- **Hybrid and textbook:** both use 4x answer weights. Halfway comparisons to the control cannot isolate answer weight from curriculum. The two new recipes differ in both prose and QA; do not attribute their entire difference to writing style. The exercises are programmatic, not evidence that a 10B-token corpus was compressed into 1B.
- **Matched passages:** 522,145 distinct parents from [FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase) get equal budgets on the two sides, up to one window. Longer passages may be cut mid-sentence. The numeric screen rejects new years, dollar amounts or percentages, not all unsupported claims. The rewritten arm uses no raw web bucket, but rewrites can still copy words from the original.
- **Checks:** pre-screened [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) provides the textbook lessons and separate passages for exercises. The new forms and code tasks are invented. They do not establish performance on a representative sample of real documents. The public reading and ARC tests have been used for development; keep a separate blind evaluation before making product claims.

## Existing alternatives

[FineWeb-HQ](https://huggingface.co/datasets/epfml/FineWeb-HQ) keeps a high-scoring tenth of documents. Selection is different from preserving the knowledge in all ten. [SalisAI's ready-made pack](https://huggingface.co/datasets/salisai/slm-pretrain-corpus) is near the desired size (estimated 1.28B tokens), but 53.5% is general web text. The strongest candidate for ready-made retrieval and question-answer exercises is [SYNTH](https://huggingface.co/datasets/SYNTH-Initiative/SYNTH). It is not part of these training runs.

The offline [SYNTH reader](../scripts/audit_synth.py) verifies the first shard from revision `694ba86cbbf0b512e4e440266854bd723307e29f`, emits source metadata and question/answer pairs, and excludes drafts. It found 106,541 complete English examples fitting one window (57,193,690 targets) among 154,674 rows. The accepted examples include 53,335,608 memorization targets and 624,350 retrieval targets. Task balance can vary by shard. Use quotas, split by parent URL and preserve seed provenance. This compatibility test does not validate factuality, license clearance or training utility.

## Rebuild

Use Python 3.12 with the project training and curation extras, pyahocorasick, and an empty output directory. Populate a local cache from the earlier [MS-100M data preparation](../data/wsp100/README.md#reproduce). The builder accepts these directory names for preexisting artifacts: `restarts` (verified 2B ranks), `mixed` (SQuAD/ROPES/DROP/Hotpot packed inputs), `text` (fresh Cosmopedia v2 token stream), `ms-50m-1b` (tokenizer), `reasoning` and `format200` (parquet files pinned by the two input manifests). Include the pinned SQuAD dev file at `dev-v2.0.json`. Do not republish third-party packs or run untrusted code from them.

```bash
for step in pairs records lessons control hybrid book; do
  python scripts/reading_billion.py "$step" "$CACHE" "$OUT" "$ARC" || exit 1
done
```

Check each rank pin against the matching entry in [bench_8gpu.py](../scripts/bench_8gpu.py). The isolated public boot runner accepts `--reading-billion` with those three caches and separate public recipient keys. This is not a customer-facing recipe.

## Evaluation

Run [the scorer](../scripts/score_reading_billion.py) with the local public return receipt, cache directory containing the tokenizer, development questions and pinned llama.cpp runtime, ARC-Easy test parquet, and a new JSON output path. It checks cache identity, uses the same 400 passage pairs and 2,365 science questions as Restarts, then checks two synthetic document probes.

Each probe uses 64 amount pairs in four layouts with two assignments, two independent questions per assignment. Order is counterbalanced. A hit requires exactly one numeric literal of the right value; the scorer accepts decimals and ignores surrounding prose. Always copying the first amount scores 50% on individual questions but 0/512 on both fields and 0/256 on all four answers across the swap. The second probe uses different amounts, wording and layouts. Both are diagnostics, not 512 statistically independent real receipts. Track answerable false refusals and genuinely unanswerable questions separately.
