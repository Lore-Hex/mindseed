# MS-50M: four reading lists, one billion predictions

The research question is whether a 49,297,408-parameter model can use a new
document, rather than memorize a library. The user gets the same token budget
in every arm. This is a public-data benchmark, not a hosted release or a
personalization pipeline. It has no API client, payment, credentials, export,
checkpoint or provider provisioning code. Do not send personal data here.

## Why these sources

- [WebOrganizer](https://arxiv.org/html/2502.10341v1) section 3 trains 50M
  proxies on 1B tokens. Its best mixture depends on the evaluation. Its larger
  model results are not scores for a 50M reader.
- [Phi-1](https://arxiv.org/abs/2306.11644) motivates the textbook arm, but
  even its small variant had 350M parameters and targeted code. Use the
  [SmolLM corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
  already on disk, not a guessed reproduction of Phi's data.
- [Tiny Search Reader](https://huggingface.co/ahkamboh/tiny-search-reader-60M)
  is a closer task match. Its author reports a 62M decoder, 10B pretraining
  tokens, reading examples during the final 30%, then additional fine-tuning.
  We test late reading at 1B **total** and do not use its weights, search
  results, commercial-restricted data or extra training epochs.
- [Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) gives us
  real questions, passages, answer spans and unsupported questions. It
  does not teach multi-document citation. [HotpotQA](https://hotpotqa.github.io/)
  is a separate candidate for that, not part of these four comparisons.

## Inputs and accounting

| Name | FineWeb-Edu | Cosmopedia v2 | Khan subset | Python-Edu | QA windows |
|---|---:|---:|---:|---:|---:|
| Education | 752,688,128 | 161,290,240 | 0 | 86,021,632 | 0 |
| Books | 644,494,336 | 247,463,936 | 22,020,096 | 86,021,632 | 0 |
| Reader | 721,566,720 | 161,290,240 | 0 | 86,021,632 | 31,121,408 |
| Books + Reader | 613,372,928 | 247,463,936 | 22,020,096 | 86,021,632 | 31,121,408 |

Books uses only the Classroom textbook and Khan streams, not its arithmetic
generator or filtered web stream. Web is always a prefix of the Education
cache. Every arm uses the same tokenizer and held-out bank. Ensure the source
and caches remain read-only during runs. Third-party data is not included in
the software license or USB archive. See [Education](education.md) and
[Classroom](classroom.md) for provenance and limitations.

The offline builder reads SQuAD v2.0 training JSON only. It formats each
passage with its title, question and first answer (or "Not stated."). Using
the Education 8192-piece tokenizer, including BOS and EOS, 89,114/130,319
records fit 256 tokens, 128,980 fit 512 and 130,302 fit 1,024. Drop the 17
oversize records rather than truncate evidence. The remaining 86,814 positive
and 43,488 negative records take 30,788,311 tokens. Pack whole records once;
fill the remaining 333,097 target slots with unused web labels. The QA windows
are dispersed through the last 30% of updates. Loss is next-token prediction
on all labels, not answer-only tuning.

Use a local research checkout with the train extra and the two verified
caches. Download [train](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json)
and [dev](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) separately.
Stanford distributes these under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
retain attribution and terms separately. Digests match
[TFDS](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/squad/checksums.tsv).
Neither the JSON nor the local token cache is published. The dev set is never
an input to the training builder. This does not rule out overlapping web text.

```sh
PY=.venv/bin/python
BASE=.local/ms-50m-1b
BOOKS=.local/classroom-1b
QA=.local/squad-reader-1b
"$PY" -I -B scripts/prepare_reader.py "$BASE" .local/train-v2.0.json "$QA"
"$PY" -I -B scripts/bench_reader.py "$BASE" --check-data
"$PY" -I -B scripts/bench_reader.py "$BASE" --check-data --textbooks "$BOOKS"
"$PY" -I -B scripts/bench_reader.py "$BASE" --check-data --overlay "$QA"
"$PY" -I -B scripts/bench_reader.py "$BASE" --check-data --textbooks "$BOOKS" --overlay "$QA"
"$PY" -I -B scripts/bench_reader.py "$BASE" --cpu-smoke --overlay "$QA" --progressive --grow
```

## Comparison protocol

Keep seed 42, 128 windows of 1,024 labels per global update, 7,630 updates
and 51,712 valid targets in the final update. Vary **only** the two data flags
first. For a single already-authorized research node, run each arm with the
same GPU count. Example:

```sh
"$PY" -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_reader.py "$BASE" --overlay "$QA" --dev .local/dev-v2.0.json
```

- Test 1, 2, 4 and 8 ranks with the same global batches. Use
  `--steps-per-stage 32` for a short three-phase probe. Ranks accumulate
  up to 16 rows per microbatch; global normalization includes any masked tail.
  `--node-hour` is the rate for the entire rented node, not the occupied GPUs.
- Compare `--shuffle` against late QA with fixed context. Independently test
  `--progressive` (256, 512, 1024) and `--grow` (6, 9, 12 blocks). Change
  phases at 25% and 70% of updates. New residual outputs start at zero.
- AdamW is the control. Test `--muon` on hidden 2-D matrices only, using
  [PyTorch Muon](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)
  with AdamW RMS matching. Use the same `--seconds` on both to compare
  training time. Each phase stops between updates; it can overshoot by one
  update. These samples skip the remainder of each phase and are not full
  runs. Compare full runs separately before adopting an optimizer.
- This reference trainer uses regular PyTorch, not the fused attested image.
  Process seconds exclude hardware allocation, boot, attestation, download
  and local inference. Only the complete verified path, from request to first
  local answer, can meet the 180-300 second goal. Require attestation on any
  hosted path. Do not mistake the process cost estimate for a provider bill.

## Quality checks

`--dev` scores 32 answerable and 32 unanswerable dev questions, sampled
deterministically and decoded greedily for up to 16 tokens. Report normalized
exact answers, explicit "Not stated" responses on negatives, and false
refusals separately. This is a format-sensitive diagnostic, not official
SQuAD leaderboard result. The `squad_v2` section separately reports standard
[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) normalized exact match
and token F1 (percent), overall and split by whether evidence exists. Use the
best gold answer for each metric. The trained "Not stated." response maps to
an empty prediction. An empty prediction scores as correct on an unsupported
question under the standard rules, so inspect the separate blank and explicit
refusal counts too. `--full-squad` uses the entire dev split, retaining the
question and most recent passage tokens on overflow. It reports truncation
count. Neither the small sample nor dev scores are blind test results.

The additional 24 manual questions rank four supplied answers
by mean conditional log probability, including citation tokens. They test
revisions, conflict, missing answers, evidence choice, and joining two facts.
These original fixtures are **evaluation only**. Four paired cases require
both the old and new answers to be correct. No claim of free-form citation
accuracy follows from this small test.

To assess an existing verified local MS-50M Q8 receipt:

```sh
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json BUILD_ID
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json BUILD_ID --full-squad
```

The previous Education and Classroom Q8 builds got 9/24 and 8/24 manual
questions respectively, both 1/4 revision pairs, both 0/32 exact answers
and 0/32 explicit abstentions. Answerable token F1 was 5.25% and 3.12%
respectively (2.63% and 1.56% overall on the balanced sample).
Classroom is **not** the new Books arm. For general science reasoning,
use the separate [ARC-Easy test procedure](classroom.md) on 2,365 four-choice
questions. Both benchmarks use fixed answer keys, not paid judge calls.
Compare new arms in the same precision with the same harness. Check that
better refusal does not come at the expense of answerable questions, track
the separate general held-out losses, and repeat promising results on fresh
questions before promoting anything. No new full GPU result is claimed.
