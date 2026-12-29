# Reasoning at 49M parameters and 1B tokens

Research note, 2026-12-29. Gemini Neon XHigh suggested a broad two-stage mix.
The shortlist below checks that proposal against primary sources and the
[returned Q8 comparisons](reader.md#does-it-answer-better). These are proposed
experiments, not results or instructions to distribute a corpus.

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
targets on CPU before spending anything. The new inputs are not yet
prepared, qualified or admitted by the training worker.

## What would count as progress?

Freeze candidates before evaluating. The new `--paired-holdout` mode
scores two independent answers on each of 400 passages. A local selection
rehearsal on the pinned SQuAD dev file at 1,024 context found zero passage
overlap with the 513 distinct passages in the 448 mixed questions, 128
answer-only prompts and original 64 pairs. This is not a blind test of
unseen articles. No model has been scored on this new split for this note.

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
