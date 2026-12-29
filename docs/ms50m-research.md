# MS-50M: what to test after Format

**Keep the 12-block decoder and the original Format data for the next
comparison. Change how much learning is left when the reading examples
arrive.** A replay of the actual training schedules found that all the
extra-weighted targets arrive in the last 30% of updates. Their average
learning rate is just 18.3% of peak. Doubling the structured text did not
improve either of the two main scores.

This is a research plan, not a new model or a change to the default.
Two independent Gemini Neon XHigh reviews covered architecture and
curriculum. Neon used search summaries; the comparisons below use the
linked papers, the Mindseed code at
[a00700e](https://github.com/Lore-Hex/mindseed/tree/a00700eb4ad95a220a0e432ea03260363fd5ff75), and local
counts from the cached ranks. Only the historical runs below have trained
models. No new GPU time was used.

## What we actually measured

Same 49,297,408 parameters, 1,000,000,000 valid next-token targets, scratch
initialization and offline Q8 grading. "Both" requires two independently
decoded correct answers from the same passage. A refusal never earns a
point here. ARC is the four-choice subset, not official full ARC accuracy.

| Existing run | Both /400 | Answers /800 | ARC-Easy /2,365 |
|---|---:|---:|---:|
| Extract (reference) | 58 | 291 | 845 |
| Format (100M structured) | **65** | **320** | **864** |
| Reason (replace 24M reading targets) | 60 | 286 | 853 |
| Format 200 (200M structured) | 63 | 312 | 847 |

[Paired results](reasoning.md#public-data-trial) and
[Format 200](reasoning.md#format-200) are one seed per recipe on reused
evaluation items. Format won 35 passages against Format 200 and lost 33.
That is not evidence of a reliable two-passage advantage. Reason had
slightly better pre-quantization perplexity on all three domains than
Format but answered fewer questions. Keep Format as the candidate to
beat, not as a proven replacement for Extract.

## Where the reading practice lands

The [reader recipe](reader.md) uses SQuAD **2.0 train**, not a guessed
number of identical SQuAD 1.1 epochs. It presents the answer sentence,
then its neighbors, then three full-context passes with sampled negatives.
The 88,251,203 reading targets include the passages, prompts and answers.
Only 3,139,581 valid labels in Format get the 32x gradient multiplier,
including answer endings and explicit refusals.

| Fraction of optimizer updates | Format marked labels | Reason marked labels |
|---|---:|---:|
| 0-70% | 0 | 0 |
| 70-80% | 1,475,312 | 1,423,711 |
| 80-90% | 835,398 | 663,726 |
| 90-100% | 828,871 | 662,682 |
| Total | 3,139,581 | 2,750,119 |

Format 200 matches Format in all four intervals. Reason changed both
the reading material and the number of marked labels (-12.4%). It is
not a clean test of whether multi-hop questions help. In future source
comparisons match the number of marked tokens, including refusal and
end-of-answer tokens, by stage as well as the raw token budget.

### Replaying the learning rate, not the model

We checked all eight cached ranks with the
[training loader and masks](../scripts/bench_8gpu.py). For each zero-based
update i, sum the valid lengths t across ranks. Count a marked labels
using the first valid-length entries of each row **after** shifting by
one for prediction, before stripping the marker (token ID >= 8,192).
Ignore padding. Assert sum(t) = 1B. First nonzero a: update index 5,341
out of 7,630. The current multiplier gives marked labels 9.16% of the
total scalar weight before accounting for learning rate.

Let x = i / 7630, w = min(1, (i+1) / 381), and u be the learning rate
as a fraction of peak. Compute the mean u on marked labels as
`sum(u*a)/sum(a)`, and their share of rate-weighted scalar weight as
`32*sum(u*a)/sum(u*(t+31*a))`.

| Schedule on identical Format ranks | Mean u, all | Mean u, marked | Marked share | Sum of rates vs current at equal peak |
|---|---:|---:|---:|---:|
| Current: w times (0.55 + 0.45 cos(pi x)) | 52.52% | 18.29% | 3.38% | 1.00x |
| Test first: w times (0.65 + 0.35 cos(pi x)) | 62.52% | 36.45% | 5.54% | 1.19x |
| Hold to 85%, then linear decay to 10% | 90.77% | 82.17% | 8.36% | 1.73x |

The last row uses w times (1 - 0.9 clamp((x-0.85)/0.15, 0, 1)).
These are schedule calculations, **not** attribution of actual parameter
updates or forecasts of accuracy. AdamW, clipping, gradient direction and
example difficulty matter. The worker reports unweighted NLL.

[Learning rate decay and curriculum, sections 4-5](https://arxiv.org/html/2511.18903v1)
shows the tradeoff between late data and convergence on larger runs.
A floor near one third worked in that setting. That motivates a test,
not a prediction. Simply moving QA earlier is also not a clear win:
[Span Early](reader.md) improved complete pairs over Span on the older
64-passage test but lost individual answers and ARC questions.

## Experiments in order

1. **Same data, higher ending rate.** Use the exact Format ranks and seed,
   peak 0.0006, fused AdamW, 131,072 batch, 32x weights and identical
   warmup. Change the cosine floor from 10% to 30%. No new kernels or
   data. If it helps, repeat at peak 0.00050404 to match the original
   sum of step rates; this tests whether simply doing larger updates
   explains the gain. Watch clipping, held-out NLL and unsupported guesses.
   The 85% hold is a more aggressive separate test, not a default.
2. **Check what was learned and forgotten.** On a diagnostic run, measure
   identical held-out factual completions and answer-vs-distractor scores
   immediately before index 5,341 and after training, in memory, without
   saving a checkpoint or advancing training RNG. Use the same precision
   for both; measure Q8 separately. A fall suggests interference. Low
   scores both times suggest missing exposure or capacity. If the fall is
   large, test 8x vs 32x answer gradients on the same ranks, not a new
   corpus at the same time.
3. **Change source, not budget.** Replace 40M ordinary web targets with
   40M short science and causal explanations from reviewed
   [Pressbooks](https://huggingface.co/datasets/common-pile/pressbooks_filtered)
   and [OER Commons](https://huggingface.co/datasets/common-pile/oercommons)
   chapters. Keep definitions with examples, worked steps and their
   conclusions. Remove navigation, answer keys and quizzes overlapping
   the evaluation. Reject the variant if too little unique cleared text
   remains; do not silently repeat it.
4. **Test evidence use.** In a separate arm, use the same reading examples
   but put questions about one passage with different answers together
   inside the 1,024-token window. Compare against shuffled ordering with
   the same complete examples, token counts, masks and stage boundaries.
   Decode one question at a time at evaluation. This tests grouping, not
   adding a new attention mask. Reserve [Quoref](https://huggingface.co/datasets/allenai/quoref)
   as a separate coreference diagnostic; do not mix its evaluation data
   into training.
5. **Test the decoder changes below**, one at a time on the winning
   schedule. Do not change tokenizer, batch, optimizer and model shape
   together. Re-run the baseline alongside any change in kernel or system
   image.

### Exact 1B curriculum for experiment 3

| Source | Format | Science variant |
|---|---:|---:|
| FineWeb-Edu | 456,243,133 | 416,243,133 |
| Reviewed science chapters | 0 | 40,000,000 |
| FinePhrase tutorials | 60,000,000 | 60,000,000 |
| FinePhrase FAQs | 40,000,000 | 40,000,000 |
| Cosmopedia v2 textbooks | 247,463,936 | 247,463,936 |
| Khan | 22,020,096 | 22,020,096 |
| Python | 86,021,632 | 86,021,632 |
| SQuAD reading | 88,251,203 | 88,251,203 |
| Total | 1,000,000,000 | 1,000,000,000 |

Why test science rather than more tutorials?
[WebOrganizer, section 3](https://arxiv.org/html/2502.10341v1) actually
trained 50M/1B proxies. Science, academic writing and questions were
favored for MMLU, while everyday/tutorial text helped different tasks.
That does not establish the winning mix for ARC or reading. The proposed
40M is a controlled 4% replacement, not a literature-derived optimum.

For grouping, [the sequence composition study, table 4](https://arxiv.org/html/2402.13991v1)
reports SQuAD 36.70 to 39.91 at 2K context and 32.79 to 41.32 at 8K
for mixed chunks vs intra-document attention. That is a **different**
intervention and longer contexts. It supports testing document boundaries,
not predicting the effect of adjacent questions here.

Keep readable text, revision and source ID, license, attribution and
transformation history per document. Filter training sources against
held-out articles, questions and near-duplicates, including rewrites.
A dataset card does not clear all underlying works for USB redistribution.
Mindseed's Apache-2.0 code license does not relicense any dataset.

## Architecture shortlist

Keep 512 width, 8 x 64 heads, RoPE, QK normalization, pre-RMSNorm, SwiGLU
and untied 8,192-token embeddings first. Local shape-only construction of
the [decoder](../src/mindseed/train.py) gave the following counts. No
weights were trained. The alternatives are designs, not supported profiles.

| Blocks | FFN width | Parameters | Question |
|---:|---:|---:|---|
| 12 | 1,536 | 49,297,408 | Current control |
| 10 | 1,984 | 49,360,640 | Does less sequential work help latency without losing QA? |
| 14 | 1,216 | 49,234,176 | Does more depth help evidence selection at the same size? |

- **First architecture test: scale the two pre-RMSNorm outputs per block**
  by 1/sqrt(block index), counting from 1. Leave the QK and final norms
  alone. [The Curse of Depth, table 1](https://arxiv.org/html/2502.05795v1)
  reports perplexity 26.73 to 25.76 at 130M/2.2B. This is not a QA
  result. Fold constant scaling into the exported norm gains and compare
  logits before and after folding, then verify the Q8 on stock llama.cpp.
- **Then compare the two depth controls.** Both are within 0.13% of
  baseline size. Keeping width fixed avoids breaking the width assumption
  in [fused QK](../scripts/fused_qk.py). FFN alignment and deeper attention
  can still cost time. [MobileLLM, table 1](https://arxiv.org/html/2402.14905v2)
  motivates a depth test at larger scale, not a universal preference for
  a deeper decoder. [EXP-020](https://huggingface.co/AryaErgin/gibc-v2-exp020)
  used a shallow 49.86M decoder but 7.2B tokens and a different ARC
  protocol. Its score is not a matched 1B target.
- **Defer GQA unless local memory is limiting.** A 13-block, 8-query,
  4-KV-head design at FFN 1,536 would be 49,298,560 parameters by
  projection arithmetic. FP16 KV storage at 1,024 positions falls from
  24 to 13 MiB per sequence, but requires new kernel and export checks.
  Tying embeddings frees 4,194,304 parameters, not the output matmul.
  Neither is a free speedup.
- **Tune AdamW before switching to Muon.** A separate peak-rate trial at
  0.0012 with the baseline schedule is more informative than jumping to
  a high value extrapolated from [Step Law](https://arxiv.org/html/2503.04715v1).
  Compare tuned optimizers including cold setup and update time, not
  only loss per step.

## Decision rule and wall clock

Report exact paired wins/losses on the same 400 passages and separately
on ARC. A candidate must improve complete pairs without losing more than
0.5 percentage points of ARC vs Format (at least **853/2,365**). Track
false refusals, unsupported guesses, individual answers, closed-book
recall and continuous choice margins. [DataDecide](https://arxiv.org/abs/2504.11393)
motivates the continuous diagnostics, not replacing actual accuracy.
Confirm finalists on three matched seeds and a fresh article-disjoint set;
include answer-changing edits to names or quantities to test reliance on
the passage rather than memorization. Never select on that final set.

[Format 200 cold timing](reasoning.md#cold-start) was 324.56 s from GPU
order on a prepared disk to first offline answer, of which 121.78 s was
training. The other 202.78 s include provisioning, setup, export and
transfer. At unchanged overhead, the loop must fall below 97.22 s to
beat five minutes. Alternatively save more than 24.56 s before or after
training. Measure cold jobs separately from warm jobs and report disk
staging separately. Keep the 450 s eight-GPU ceiling and the separate
3,600 s [single confidential B300](single-b300.md) ceiling. No result here
demonstrates a sub-five-minute or confidential run.
