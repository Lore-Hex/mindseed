# Reasoning at 49M parameters and 1B tokens

Research note, 2026-12-29. Gemini Neon XHigh suggested a broad two-stage mix.
The shortlist below checks that proposal against primary sources and the
[returned Q8 comparisons](reader.md#does-it-answer-better). The design is
followed by a [public-data trial](#public-data-trial), not a recommendation
to redistribute training data.

## What transfers to this budget?

1. **Same scale.** [WebOrganizer, Section 3 and Appendix](https://arxiv.org/html/2502.10341v1)
   trained 512 proxies per partition scheme at 50M/1B. Mixtures targeting
   MMLU favored science, academic text and questions; HellaSwag favored
   tutorials and more everyday subject matter. Its proxies use a different
   tokenizer, and the downstream table for larger models is not an MS-50M
   prediction. Keep factual and applied reasoning as separate outcomes.
2. **Nearby scale.** [WRAP, Figure 7](https://arxiv.org/pdf/2401.16380)
   compares rephrasings at 128M/3B. Which style helped depended on the
   evaluation domain. The [FinePhrase paper](https://arxiv.org/abs/2604.13977)
   favors structured transformations over ordinary paraphrases in its setting.
   Neither establishes an accuracy gain for this model. Test a small
   replacement with the same source facts instead of assuming more synthetic
   content is always better.
3. **Similar size, different compute.** [Lune-58M-Base](https://huggingface.co/ZolMik2004/Lune-58M-Base)
   reports 41.6% ARC-Easy normalized accuracy with the evaluation harness,
   **5.0B** pretraining tokens plus a fresh-text layer, two languages and a
   hybrid architecture. Not 3.5B tokens. [SmolLM-135M](https://huggingface.co/blog/smollm)
   used 600B. Neither is matched to the tokenizer, data, scoring or compute
   of the [Mindseed ARC protocol](classroom.md).
4. **Mechanism, not a leaderboard.** Controlled studies on
   [fact extraction](https://arxiv.org/abs/2309.14316),
   [manipulation](https://arxiv.org/abs/2309.14402) and
   [compositional arithmetic](https://arxiv.org/abs/2407.20311) motivate
   multiple views of a fact and short, verifiable intermediate operations.
   Success on synthetic tasks does not establish general reasoning. Long
   teacher traces also crowd out examples in a 1,024-token window.

## The first four datasets to try

- **Structured explanations:** [HuggingFaceFW/finephrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase)
  `faq` and `tutorial`. Read the completed `rollout_results[0].text`, not
  the top-level `text` (the original FineWeb-Edu document). Retain the source
  ID. Reject empty, truncated, question-only or mismatched rewrites. Use a
  single version per source across a split. Audit a sample against the
  original: the generated text can introduce unsupported claims.
- **Apply a rule to a new situation:** [allenai/ropes](https://huggingface.co/datasets/allenai/ropes)
  train. [ROPES](https://aclanthology.org/D19-5808/) pairs a causal
  background with a situation. Keep questions whose correct entity changes
  when the direction of the question changes. Split by background. This is
  the first test of following the question rather than copying a noun.
- **Choose evidence:** [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
  distractor train. Use the [supporting fact annotations](https://hotpotqa.github.io/).
  Preserve all required sentences and at least one plausible distractor;
  randomize order. Compare answer alone with one short supporting sentence
  followed by the answer. Omit examples whose evidence cannot fit.
- **Count, compare and subtract:** [ucinlp/drop](https://huggingface.co/datasets/ucinlp/drop)
  train. [DROP](https://arxiv.org/abs/1903.00161) provides answer labels,
  not a unique program. Only add an intermediate equation if its operands
  are present and the operation can be checked unambiguously. Otherwise
  train the answer directly. Do not invent rationales.

The cards list ODC-By for FinePhrase, CC BY 4.0 for ROPES, and CC BY-SA 4.0
for HotpotQA and DROP. Keep source URLs, versions, notices and attribution
per dataset. Database licensing is not permission for every underlying
document. Keep candidates fetch-only for research pending content and
redistribution review. Apache-2.0 covers Mindseed code, not those datasets.
No weights, remote teacher calls or downloads are required to read this note.

## First experiment, not a new default

Use [Extract](reader.md#extract-weight-the-answer-not-the-passage) as the
baseline. Keep 49,297,408 parameters, the same 8K vocabulary, context,
seed, optimizer, loss weights, 7,630 updates and 1,000,000,000 valid
targets. Count next-token labels, not file bytes, prompts or padding.

| Targets | Control | Format only | Format + reasoning |
|---|---:|---:|---:|
| Web text | 556,243,133 | 456,243,133 | 456,243,133 |
| FinePhrase tutorial / FAQ | 0 | 60M / 40M | 60M / 40M |
| Textbooks | 247,463,936 | 247,463,936 | 247,463,936 |
| Khan | 22,020,096 | 22,020,096 | 22,020,096 |
| Python | 86,021,632 | 86,021,632 | 86,021,632 |
| SQuAD training windows | 88,251,203 | 88,251,203 | 64,251,203 |
| ROPES / HotpotQA / DROP | 0 | 0 | 3M / 15M / 6M |

1. **Start with format only.** For a content-matched control, use original
   FinePhrase source text for the same 100M web allocation and run it as
   well as the existing Extract reference. Group by source ID before
   splitting. Since lengths change, report source overlap and any web
   fill rather than claiming identical exposure.
2. Only then trade **24M repeated reading targets** for three reasoning
   sources. Use the same late reading window. Start with direct answers.
   Test short evidence lines as a separate variable. Limit reuse to three
   passes per new example; if there is too little clean data, fill with
   disjoint control windows and report actual counts. Never break an
   example to meet a quota.
3. Neon suggested a longer stable learning rate and a 200M mixed cooldown.
   Test that separately against identical shuffled data. Changing the
   optimizer schedule and five data sources together would hide the cause.
   Do not persist or share an intermediate model to reduce cost.

Build locally from pinned train revisions only. Hold out evaluation source
documents, exact questions and near-duplicates across corpora, including
web text and rewrites. Log rejected counts and hashes, not prompts. Reject
overlength examples before packing. Recheck rank digests and total valid
targets on CPU before spending anything. The pinned inputs below are for
public benchmarks only, not confidential or customer jobs.

## What would count as progress?

Freeze candidates before evaluating. The new `--paired-holdout` mode
scores two independent answers on each of 400 passages. A local selection
rehearsal on the pinned SQuAD dev file at 1,024 context found zero passage
overlap with the 513 distinct passages in the 448 mixed questions, 128
answer-only prompts and original 64 pairs. This is not a blind test of
unseen articles. The split was fixed before scoring the three models below.

```sh
# BASE and the local Q8 build IDs are from the reader experiment.
.venv/bin/python -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json \
  "$CONTROL_ID" "$TRIAL_ID" --paired-holdout
```

Use the paired bit strings (`dev.order`) for wins/losses and a two-sided
exact paired test. The primary outcome is both answers correct, not overall
mixed accuracy. Gate on the full four-choice ARC-Easy comparison too:
do not trade more than 0.5 percentage points of science accuracy for
reading performance. Report false refusal, unsupported guesses, held-out
perplexity and training time separately. Confirm a winner on another seed
and a fresh set before promoting it. As a follow-up, swap names or
quantities in both the passage and references; require the predicted
answer to change with the evidence.

## Public data trial

2026-12-29, [pinned worker e7d945a](https://github.com/Lore-Hex/mindseed/commit/e7d945a5f9b6948eda6e77f7d18070463cc0cb0f).
One non-confidential Verda FIN-03 8 x B300 Spot node, public text only.
No attestation or private inputs. Extract was re-scored from its existing
verified Q8, not retrained or charged again. The models were graded on the
Mac after download. No weights are published here.

**Format led on both tests.** Its gain over Extract is not conclusive, so
keep Extract as the reference and repeat Format on a fresh seed and split
before changing the default. Replacing another 24M targets with the three
QA sources did not improve the point estimates over Format.

| Recipe | Both answers right | Individual answers | ARC-Easy (four choices) |
|---|---:|---:|---:|
| Extract | 58/400 (14.50%) | 291/800 (36.38%) | 845/2,365 (35.73%) |
| Format | 65/400 (16.25%) | 320/800 (40.00%) | 864/2,365 (36.53%) |
| Reason | 60/400 (15.00%) | 286/800 (35.75%) | 853/2,365 (36.07%) |

Paired wins/losses against Extract, two-sided exact McNemar p-values:

| Trial | Passages | ARC-Easy |
|---|---:|---:|
| Format | 36/29, p=0.457 | 213/194, p=0.372 |
| Reason | 29/27, p=0.894 | 200/192, p=0.724 |

Reason vs Format: 25/30 passages (p=0.590), 158/169 science questions
(p=0.580). One training seed each. Both pass the 0.5-point ARC regression
threshold by point estimate only. This is the [Mindseed ARC subset](classroom.md),
not an official full ARC score. The passage test has no unanswerable items:
refusals earn no credit and this cannot measure unsupported guesses.
The first offline completion was a latency check, not a quality metric.
Neither new model supplied Paris when completing "The capital of France is".

Held-out perplexities from the shared evaluation bank before Q8 export
(web / textbooks / Python): Extract 21.97 / 9.59 / 4.28, Format
22.10 / 9.52 / 4.24, Reason 21.95 / 9.43 / 4.23. Lower perplexity for
Reason did not translate into higher scores than Format.

### Timing and cost

| Seconds | Format (cold GPU order) | Reason (warm request) |
|---|---:|---:|
| Rank zero setup | 43.25 | 31.11 |
| Training loop | 121.85 | 121.78 |
| Worker process including export | 168.99 | 155.48 |
| Request to encrypted download | 329.33 | 169.24 |
| Request to verified local Q8 | 330.07 | 170.02 |
| **Request to offline CPU completion** | **330.20** | **170.16** |

Intervals overlap. Format includes ordering the GPU VM on a prepared disk.
Reason starts only after the Mac verifies and runs Format, on the same VM,
with fresh random initialization. The two requests together took 500.36 s.
Separately, building and detaching the disk on a CPU VM took 237.38 s.
From CPU order through the first answer was 570.01 s and through both
answers was 740.18 s, excluding corpus preparation and benchmark scoring.
Do not attribute the time difference to the data or claim a cold five-minute run.

The cold GPU order reached provider running at 49.15 s. A 46.60 s guest
uptime read bracketed by 157.36 and 159.60 s on the client puts worker
entry at about 149-151 s (38.40 s guest uptime). Rank zero finished imports
and input checks at 3.38 s, before the CUDA gate at 12.24 s. Erasing that
import time alone cannot recover the missing 30.20 s. Aim for worker entry
by 115 s with a prepared disk, or amortize startup across queued jobs.
The difference from the [prior cold result](reader.md#measured-boot-and-native-binary-limits)
of 329.37 s is less than one second.

One shared order at $48/node-hour with a
[ten-minute Spot minimum](https://docs.verda.com/release-notes/verda-api-changes/#spot-minimum-commitment).
The net project balance change after cleanup was **$8.65** including
staging and concurrent storage. That is about $4.33 per model if split
evenly, not an itemized price or the cost of an independent cold launch.
Deletion was requested at 501.90 s from the GPU order. The two temporary
VMs, boot disk and temporary SSH key were verified gone.

### Recipe details

Both new recipes use 49,297,408 parameters, the same 8K tokenizer, seed 42,
1,000,000,000 valid prediction targets and Extract's 32x answer loss weight.
Format replaces 100M web targets with 127,331 tutorial and 77,511 FAQ
examples. Reason keeps those same windows but replaces 24M late SQuAD
targets with 11,045 ROPES, 29,967 HotpotQA and 15,590 DROP examples.
Only ROPES needed a second pass. This compares *recipes*: the original
web sources were not matched to the FinePhrase sources. Reason vs Format
isolates the second change better than Reason vs Extract.

The additions exclude matches to normalized 13-word spans of SQuAD dev
passages/questions and ARC-Easy test questions (full matches for shorter
texts of at least three words). This rejected 137 rewrite and 430 QA
candidates. It does not exclude paraphrases or prove that the unchanged
base corpus is clean. Evaluation answers are not used for filtering.

### Rebuild the training data

Start from [Extract](reader.md) and its pinned eight rank files. Use the
local preparation environment with PyArrow, SentencePiece, NumPy and
`pyahocorasick==2.2.0`. Download the ten training shards in
[reasoning_inputs.json](../scripts/reasoning_inputs.json) into `$INPUT`
using its filenames. The preparer checks the SHA-256 values. Keep the
SQuAD dev JSON and ARC-Easy test parquet separate.

```sh
python scripts/prepare_reasoning.py format "$BASE" "$INPUT" "$DEV" "$ARC" "$INPUT/format"
python scripts/prepare_reasoning.py reason "$BASE" "$INPUT" "$DEV" "$ARC" "$INPUT/reason"
python scripts/prepare_reasoning.py ranks "$BASE" "$INPUT" "$BOOKS" "$QA" "$EXTRACT_RANKS" "$INPUT/ranks"
python scripts/transfer_pair.py encode "$INPUT/ranks"
```

The transfer contains Format plus only the changed Reason rows: 1.397 GB
instead of 4.012 GB uncompressed. Put the eight compressed files at the
staging root and each recipe's tokenizer, mix, held-out file and rank
manifest under `cache-format/` or `cache-reason/`. Run
`python scripts/transfer_pair.py decode "$STAGING_ROOT"` before ordering
the GPU. Both reconstructed caches must match the pinned manifests.

Use the [comparison drop-in](../scripts/public-boot/comparison.conf) only
on a disposable public benchmark host. Supply distinct recipient public keys.
Format starts at boot; the operator signals Reason with a new, empty,
root-owned `/dev/shm/ms-public-next` file within 60 seconds of the first
encrypted result. Each job starts fresh processes, model and optimizer.
No intermediate weights pass from one job to the next.
