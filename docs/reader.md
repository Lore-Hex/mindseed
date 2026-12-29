# MS-50M: four reading lists, one billion predictions

The research question is whether a 49,297,408-parameter model can use a new
document, rather than memorize a library. The user gets the same token budget
in every arm. This is a public-data benchmark, not a hosted release or a
personalization pipeline. It has no API client, payment, credentials, export,
checkpoint or provider provisioning code. Do not send personal data here.

## Why these sources

See [Reasoning at 49M](reasoning.md) for the literature review, next
one-billion-target comparisons and a separate 400-passage evaluation.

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

## Eight-GPU comparison

The reference trainer above does not export weights. For the isolated **public
data only** comparison, use the fixed rank-cache path below. It uses the same
global windows and late QA schedule, split into contiguous blocks of 16 rows
per GPU. The root of each comparison identifies the base tokenizer, evaluation
bank, recipe and ordered rank digests. The combination of eight files is
checked before use, as is each individual worker's partition.

```sh
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-education
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-books --textbooks "$BOOKS"
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-reader --overlay "$QA"
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-books-reader --textbooks "$BOOKS" --overlay "$QA"
```

Inside a fresh loopback-only network namespace on the B300 host, with swap
disabled and an empty, owner-only RAM directory at `/dev/shm/mindseed-return`:

```sh
NAME=books-reader
"$PY" -I -B scripts/launch_8gpu.py "cache-$NAME" kernels --public-mix "$NAME"
```

Use one fresh process group per run. The fixed profile, full training budget,
seed, fused Q/K and loss kernels are the same for all four jobs. The operator
must seal the Q8 file to a fresh client key, clear the temporary return directory
on every exit and verify the result locally before timing the first completion.
No operator key, personal files or inference prompts belong on the rented node.
Mark these receipts non-attested. Transport encryption alone does not protect
against the host. The attested worker rejects these flags and accepts only its
pinned Education job.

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
questions before promoting anything.

## Four-way run, 2026-12-28

We trained from scratch in the order below on **one non-attested** FIN-03
Verda Spot instance (8 x B300 SXM6 AC). This was a public-corpus comparison
at [cd5b503](https://github.com/Lore-Hex/mindseed/commit/cd5b5037fa81f0e3e34de5bd16c1a07d6f9b0401),
not confidential computing. No private inputs or pre-existing weights were
used. Each job started eight new processes, trained 49,297,408 parameters
on one billion targets and returned a 52,615,968-byte Q8 GGUF. Each return
was sealed to its own locally generated key. The Mac decrypted it, checked
the receipt, kernels and file digest, then ran an offline greedy completion
of up to 12 tokens. None gave Paris for "The capital of France is".

All times in seconds. The process, cache and answer columns are cumulative
from the start of **that job** on the prepared instance. The last time
column runs continuously from the original order and includes earlier jobs.
Only the first row measures a cold start. Local scoring ran separately.

| Mix | Train loop | Process | Local cache | Local answer | From order | Job USD* |
|---|---:|---:|---:|---:|---:|---:|
| Education | 118.97 | 161.43 | 182.60 | 186.45 | 528.85 | 2.49 |
| Books | 118.87 | 158.43 | 181.01 | 184.81 | 713.66 | 2.46 |
| Reader | 118.77 | 157.92 | 179.13 | 183.02 | 896.69 | 2.44 |
| Books + Reader | 118.78 | 157.98 | 185.43 | 185.85 | 1082.55 | 2.48 |

\* Job USD is elapsed time to local completion times the observed $48/hour
node price. These are allocations, not four separate invoices. The shared
342.40 s before the first job is another $4.57 at that rate. Neither estimate
includes cleanup, separate confidential diagnostics or ongoing storage.
From the provider's creation and delete-request timestamps the public
comparison occupied 1,083.76 s, approximately $14.45 at the quoted rate.
The observed project balance fell $22.99 across this comparison, two
unsuccessful confidential connection checks, and storage. This is a net
project debit after prepaid time adjustments, not a per-instance invoice.
All temporary compute, keys and the public scratch OS were removed. The
existing preloaded confidential boot disk was retained detached.

The provider reported the node running at 54.23 s. SSH was usable at
166.25 s, dependencies installed at 247.64 s, public transfer complete at
332.92 s and all caches checked at 342.40 s. The GPU deletion request
followed the last verified return, before local grading finished. To finish
a cold compile under 300 s at the slowest observed job time, allocation,
boot, verification and input preparation together must take **under 113.56 s**.
Removing upload time alone would not have met that budget on this boot.

### Results and limits

ARC-Easy used the [same four-choice subset](classroom.md), b13733, fixed
question order and normalized continuation scores on the M4 Max with
`--test --arc-metal`. Use the same backend for every arm. Education on CPU
got 795/2,365 instead of 794; five individual outcomes changed. The local
Metal pass took 37-42 seconds per model. These are not leaderboard scores.

| Mix | ARC-Easy correct | vs Education (pp) | Wins / losses | Paired p | Manuals /24 |
|---|---:|---:|---:|---:|---:|
| Education | 794 (33.57%) | 0 | n/a | n/a | 9 |
| Books | 816 (34.50%) | +0.93 | 157 / 135 | 0.219 | 10 |
| Reader | 832 (35.18%) | +1.61 | 165 / 127 | 0.030 | 5 |
| Books + Reader | 807 (34.12%) | +0.55 | 166 / 153 | 0.502 | 5 |

The p-values are unadjusted two-sided exact McNemar tests. None clears
0.05 after a Bonferroni correction for three comparisons (best adjusted
p = 0.091). These are paired questions, not independent training seeds.

SQuAD 2.0 used the same 32 answerable and 32 unsupported dev questions,
not the full dev split. EM and F1 below use standard normalization, so a
match can differ from the raw literal answer check. No output was blank.

| Mix | Overall EM / F1 (%) | Answerable EM /32 | Answerable F1 (%) | Correct refusals /32 | False refusals /32 |
|---|---:|---:|---:|---:|---:|
| Education | 0 / 2.01 | 0 | 4.02 | 0 | 0 |
| Books | 0 / 2.25 | 0 | 4.49 | 0 | 0 |
| Reader | 37.50 / 39.60 | 0 | 4.19 | 24 | 26 |
| Books + Reader | 40.63 / 41.70 | 1 | 5.27 | 25 | 26 |

Always refusing would score **50% overall exact match** on this balanced
sample. The large apparent gain mostly reflects learning to refuse, not
extracting answers. Neither QA variant solved a paired manual revision;
Education and Books each solved one of four.

| Local Q8 perplexity (lower is better) | Web | Cosmopedia | Python |
|---|---:|---:|---:|
| Education | 20.08 | 9.84 | 4.09 |
| Books | 20.13 | 8.90 | 4.05 |
| Reader | 19.98 | 9.93 | 4.13 |
| Books + Reader | 20.13 | 9.04 | 4.11 |

Keep Education as the default. Test more positive answer spans and
answer-weighted loss against the unchanged control before promoting a
Reader mix. Evaluate refusals and answer extraction separately on new data.
Keep the token budget fixed and repeat across seeds.

### Extract: weight the answer, not the passage

This public-only MS-50M experiment starts from scratch, not from a Books
checkpoint. It keeps the Books tokenizer, 49,297,408 parameters, seed 42,
7,630 updates and 1,000,000,000 next-token targets. The allocation is
247,463,936 textbook, 22,020,096 Khan, 86,021,632 Python, 556,243,133 web
and 88,251,203 reading targets, counting repeats. Small gaps at the ends
of reading windows are filled with disjoint web tokens.

Only SQuAD **train** enters the cache. In the final 30% of updates we
interleave five passes: the sentence containing the annotated answer text,
then that sentence with its neighbors, then three full-context passes.
The short contexts use the first exact match and are for training only.
Each full pass also samples 20% of unsupported questions. The recipe
contains 434,082 positive and 26,218 negative presentations. Long records
are omitted rather than split. The 3,139,581 answer and answer-EOS targets
receive 32 times the ordinary gradient, including explicit refusals.
The trainer strips the marker from inputs and targets before running the
decoder or loss kernel. Reported token loss remains unweighted.

Rebuild from the verified Education and Classroom caches above:

```sh
PY=.venv/bin/python
BASE=.local/ms-50m-1b
"$PY" -I -B scripts/prepare_extract.py "$BASE" .local/train-v2.0.json .local/extract-qa
"$PY" -I -B scripts/prepare_ranks.py "$BASE" .local/extract-ranks \
  --textbooks .local/classroom-1b --extract .local/extract-qa
```

The checked rank root is
`2e607996c25ffa62e801598093b9f8506451ee51ba21ff75db6788dd340256c6`.
Use `--public-mix extract` with the eight-GPU public benchmark. For a
single H100 use `bench_8gpu.py` directly with `--public-mix extract --single`
in the same isolated environment. This adds the eight microbatch gradients
before clipping and updating, using the SM90 loss kernel without the SM103
QK fusion. Do not expect bit-identical weights. Neither mode can be used
with the measured guest's private return protocol.

Grade the downloaded Q8 using the same Mac, llama.cpp b13733 and the
same held-out files. Set `TEST` to the pinned ARC-Easy test Parquet and
`ID` to the new local build ID.

```sh
export MINDSEED_LLAMA_DIR="$PWD/.local/llama-b13733"
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json "$ID"
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json "$ID" --additional
"$PY" -I -B scripts/score_classroom.py "$ID" --base "$BASE" --arc "$TEST" --test --arc-metal
"$PY" -I -B scripts/score_classroom.py "$ID" --base "$BASE" --arc "$TEST" --test --arc-metal --sample-100
```

The last command is a convenience subset: 100 items drawn without
replacement by Python's Random(1997) after filtering to four distinct
choices. Use the full set for model comparisons. Reading scores on the
64-item development sample are exploratory; it was used to choose this
intervention. Report answerable exact match, correct refusals and false
refusals in addition to aggregate EM and F1. The `--additional` selection
excludes the original 32 eligible questions of each class, then takes the
next 128 per class. It tests different questions, not necessarily different
articles. It is still a dev sample, not a blind leaderboard evaluation.

### Extract results: confidential H100 hardware, public benchmark

One VoltageGPU H100 80 GB, Intel TDX, trainer revision `636c276`. The
Mac verified a fresh challenge, signed Intel TDX quote and current TCB
and revocation status, plus the NVIDIA attestation result for one GH100.
The guest reported GPU confidential mode on. There was no GPU fabric.
**Not a private workload admission**: the stock guest software and
training endpoint were not independently measured and pinned. See
[the provider's measurement limitations](https://voltagegpu.com/proofs).
Only public training data was used. The VM had one active swap device;
the operator disabled it and verified no active swap and a tmpfs output
directory before training. The training process used a separate network
namespace with loopback only. Only the sealed model returned to the Mac.

| Milestone | Elapsed since rental request |
|---|---:|
| SSH ready | 147 s |
| Hardware evidence checked | 177 s |
| Runtime installed | 282 s |
| Runtime and compressed rank upload complete | 448 s |
| Trainer launched | 455 s |
| Encrypted Q8 ready | 2,838 s |
| Verified Q8 and local completion | 2,857 s |

The 1,377,663,981-byte compressed cache was prepared before the request.
Installation overlapped transfer. The loop took **2,361.77 s** at 423,411
targets/s. From trainer launch through first offline completion took
2,401.08 s; the cold path took **2,856.54 s**, not five minutes. Q8 size:
52,615,968 bytes. Balance differences after release: $5.71 for the run,
$0.04 for an earlier attempt stopped at RAM preflight. Both VMs and
their temporary SSH keys were removed. No weights are published.

| Same local Q8 evaluation | Books + Reader | Extract |
|---|---:|---:|
| Exact answers /32, SQuAD-normalized | 1 | 13 |
| False refusals /32 | 26 | 6 |
| Correct refusals /32 | 25 | 15 |
| Overall exact /64 | 26 | 28 |
| Overall F1 (%) | 41.70 | 48.13 |
| Answerable F1 (%) | 5.27 | 49.39 |
| Manuals /24 | 5 | 6 |
| Both manual editions correct /4 | 0 | 0 |
| ARC-Easy convenience sample /100 | 29 | 31 |
| ARC-Easy full /2,365 | 807 | 826 |
| Perplexity: web / Cosmopedia / Python | 20.13 / 9.04 / 4.11 | 21.88 / 9.62 / 4.26 |

Full ARC changed by +0.80 percentage points (209 wins, 190 losses,
two-sided paired p = 0.368). Do not infer a general reasoning improvement.
The comparison changes both the curriculum and loss weighting, and
the earlier baseline used eight B300s with fused QK rather than one
H100. This is not a controlled ablation of any one intervention.

| Additional 256 questions | Books + Reader | Extract |
|---|---:|---:|
| Exact answers /128 | 11 | 49 |
| False refusals /128 | 97 | 16 |
| Correct refusals /128 | 99 | 51 |
| Answerable F1 (%) | 10.03 | 47.93 |
| Overall exact (%) | 42.97 | 39.06 |
| Overall F1 (%) | 43.68 | 43.89 |

Extract learned to produce more correct spans, but the 38 new exact
answers did not offset the 48 lost correct refusals on the additional set.
Both models score below always refusing (50% exact) on this balanced
sample. Keep Education as the default. The next comparison should retain
span supervision and test more hard negatives, tracking false answers
and false refusals separately on untouched questions.

## Grounded: retaining the full negatives

This public-only comparison keeps the two short answerable stages and three
full-passage stages of Extract. Instead of sampling 20% of the unanswerable
training questions in each full stage, retain all that fit: 43,488 per pass.
The additional windows replace web targets, not other questions. The budget
is still exactly one billion. No dev questions enter the overlay.

Both Grounded variants use the **same eight rank files**. For positive
answers including EOS, multiply the gradient by 32. For explicit refusals
use 16 (`grounded-16`) or 32 (`grounded`). Both strip target markers before
embedding and loss. The recipe name is part of the receipt root even when
two recipes have identical rank bytes. Both use one FP32 norm on the shared
gradient buffer instead of a host check per step. Any nonfinite norm stays
flagged through the next loss report, including the last step, blocking export.
Extract uses the original clipper, so comparisons against it change both
the curriculum and the reduction path.

```sh
"$PY" -I -B scripts/prepare_extract.py "$BASE" .local/train-v2.0.json qa-grounded --grounded
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-grounded --textbooks "$BOOKS" --extract qa-grounded --grounded
# One run at a time, with the network namespace and RAM-only return rules above.
"$PY" -I -B scripts/launch_8gpu.py cache-grounded kernels --public-mix grounded-16
# Use --public-mix grounded for the equal-weight arm, same cache.
# On the Mac, after checking the Q8 return:
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json "$ID" --grounded-check
```

The last command skips the first 32 + 128 eligible prompts per class, then
scores 64 answerable and 64 absent cases. This is a third disjoint question
sample from the same dev split, not a new corpus or blind test.

### Separate confidential candidate

[Confidential Cloud](https://console.confidential.ai/docs/gpus) lists a
whole-board TDX `g1-b300.8x` in `latam-central-1`. Check `purchaseOptions`,
`spotPrice`, and location-specific `spotAvailable` in `GET /v1/sizes` with a
[Cloud catalog key](https://console.confidential.ai/docs/authentication).
The reservation list price is not a Spot quote. Catalog presence is not
capacity or an attestation. The public runs below used Verda instead.

Before a private trial, bind the session to the measured training process
as well as the VM, all eight GPUs and encrypted NVSwitch topology. An SSH
login to a verified vendor image does not establish which training code
runs afterward. The existing Verda SNP check is not a TDX verifier.
Only public data and code belong on host-visible cache disks.

### Public B300 results, 2026-12-29

One ordinary Verda Spot node, 8 x B300, FIN-03, trainer
[`fd63ff6`](https://github.com/Lore-Hex/mindseed/commit/fd63ff609c70b7da3bf43ae9faf0769f57724c9f).
Each run initialized a fresh MS-50M at seed 42, trained 1,000,000,000
targets in 7,630 steps and sealed a 52,615,968-byte Q8 GGUF for the Mac.
All three local checks verified the recipe, rank-cache use, kernels, target
count, model size and digest. The training processes ran with loopback only.
These are **not attested runs**. No weights are distributed.

| Run order | Train (s) | Process (s) | Local cache (s) | First offline answer (s) | Prorated job USD |
|---|---:|---:|---:|---:|---:|
| Grounded-16 | 119.52 | 163.47 | 189.48 | 193.76 | 2.58 |
| Extract | 121.29 | 162.58 | 197.50 | 200.63 | 2.68 |
| Grounded (32) | 119.50 | 160.83 | 181.64 | 181.88 | 2.43 |

All columns measure that job from a prepared machine, not three independent
boots. **Cold request to local answer: 562.58 s**, not under five minutes.
SSH worked at 163.78 s, the runtime was ready at 247.53 s, transfer ended at
358.41 s and both rank caches passed at 368.82 s. Even eliminating all work
between SSH and the first job would leave 357.54 s on this boot. To hit 300 s
at the fastest prepared time, reduce pre-job work to under 118.12 s or overlap
it with training. The roughly 1.5% shorter loops are single observations, not
a controlled speedup: training data changed too, and return latency varied.

At $48/hour, the 946.49 s from instance creation to deletion request would
prorate to $12.62. **Observed balance change: $16.01** for the project over
the experiment, not three separate invoices. This includes any storage and
billing adjustments. Verified removal of the instance, disposable OS volume
and temporary SSH key. Scoring used the Mac, not another rental.

| Same local Q8 tests | Extract | Grounded-16 | Grounded (32) |
|---|---:|---:|---:|
| Original 64, EM / F1 (%) | 40.63 / 46.51 | 50.00 / 53.20 | 50.00 / 54.34 |
| Additional 256, EM / F1 (%) | 38.28 / 40.78 | 48.05 / 50.36 | 44.53 / 46.68 |
| Next 128, EM / F1 (%) | 29.69 / 33.58 | 43.75 / 47.03 | 42.97 / 45.90 |
| Pooled 448, EM / F1 (%) | 36.16 / 39.55 | 47.10 / 49.81 | 44.87 / 47.55 |
| Exact answers /224 (SQuAD normalization) | 80 | 77 | 56 |
| Correct refusals /224 | 82 | 134 | 145 |
| False refusals /224 | 38 | 70 | 81 |
| Answerable F1 (%) | 42.48 | 39.80 | 30.37 |
| Manuals /24 | 6 | 6 | 7 |
| ARC-Easy sample /100 | 36 | 31 | 36 |
| ARC-Easy full /2,365 | 845 | 821 | 830 |
| Perplexity: web / Cosmopedia / Python | 21.97 / 9.59 / 4.29 | 22.53 / 9.75 / 4.32 | 22.63 / 9.77 / 4.30 |

On the new 128, Grounded-16 answered 16/64 versus 15/64 for Extract and
correctly declined 40/64 versus 23/64. On the pooled set it avoided 52 more
unsupported answers but lost three exact spans and falsely declined 32 more
answerable questions. Always abstaining would still get 50% EM and F1.
The full ARC comparison to Extract was inconclusive (paired two-sided
p = 0.271 and 0.499 respectively). No model got both manual editions right
on any pair or completed "The capital of France is" with Paris. Do not
promote these variants. The next target is answer extraction and evidence
selection, not a larger blanket reward for refusing.

## Span: finding the answer

Span keeps 49,297,408 parameters, the same tokenizer, Books base, seed 42,
and exactly 1B targets. It adds a stage with 85,199 follow-up questions from
SQuAD 2.0 **train**. Each follow-up asks about the same paragraph as the
preceding question but has a different answer. Only the new answer gets
extra weight. The three final full-passage passes sample half the negatives.
Gradient multipliers: first positive answer token 96, remaining answer
tokens including EOS 32, explicit refusals 16, everything else 1. The
class marker is removed from both IDs and labels before model execution.
The architecture and inference prompt format are unchanged.

```sh
"$PY" -I -B scripts/prepare_extract.py "$BASE" .local/train-v2.0.json qa-span --span
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-span --textbooks "$BOOKS" --extract qa-span --span
# Same overlay and budget, QA starts at 50% of updates instead of 70%:
"$PY" -I -B scripts/prepare_ranks.py "$BASE" cache-span-early --textbooks "$BOOKS" --extract qa-span --span --early
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json "$ID" --span-check
"$PY" -I -B scripts/reader_exam.py "$BASE" .local/dev-v2.0.json "$ID" --paired-check
```

Both checks run locally after verified return. With seed 1997 the Span check
it skips the first 224 eligible answerable prompts from the earlier reading
samples, excludes repeats, and takes the next 128 answerable prompts. A
blank or refusal gets zero. No answers from this check are used in training.
Compare answerable exact match and token F1 first, then check whether gains
transfer to the mixed samples, manuals and ARC. All reading samples are
drawn from SQuAD dev, not necessarily from distinct articles.

The paired check then excludes all passages from those 352 answerable
prompts. It takes 64 more passages, each with two questions that have no
accepted answer in common after SQuAD normalization. Decode one question
at a time with no answer choices and no access to the other question or
prediction. Report both individual exact answers and pairs with **both**
answers exact. A strategy of repeating one answer per passage scores zero
complete pairs. This is a diagnostic, not an official SQuAD score.

### Cold boot, public experiment only

This is a disposable benchmark, **not a private data path**. On a CPU VM
with a compatible CUDA boot image, stage the committed code in
`/opt/mindseed`, the locked `train` and `slot` extras in `.venv`, the verified
`cache-span-early` and the two SM103 cubins in `kernels`. Recheck every rank hash
after transfer. There are no model weights on the disk. Put only the 32 raw
bytes of a fresh NaCl recipient public key in `recipient.pub`; the private
key stays in the client's memory.

Use an unprivileged `mindseed` service user with read access. Check the GPU
groups and runtime imports. Verify and enable
[`mindseed-public.service`](../scripts/mindseed-public.service) for the next
boot, without starting it on the CPU. Stage a separate one-use GPU SSH host
identity, pin its public half locally and validate the next boot's SSH config.
Cloud-init can replace the default keys between instances; do not turn off
host verification. Release CPU compute, keep the disk for one GPU order and
verify that it is detached. Arm a separate deletion guard before ordering.

The supplied unit runs Span Early. For the original Span recipe, remove
`--early` from ExecStart and supply `cache-span` instead. In the early
version the trainer processes can import PyTorch while the parent waits
for CUDA. A fresh readiness marker in the owner-only return directory gates
access to the devices; a timeout or failed check aborts the process group.
Compile the runtime bytecode during staging. Keep generated CUDA caches
on tmpfs only. Do not add a GPU-worker network dependency.

The unit starts without waiting for the operator to log in. The
[worker](../scripts/public_boot.py) requires loopback-only networking,
tmpfs with swap disabled and eight distinct B300s with CUDA ready. It seals
the receipt and GGUF to the recipient in RAM, then publishes the ciphertext
atomically at `/dev/shm/ms-public-sealed`. After checking the host key,
retrieve and decrypt locally. Check the Span root, kernel hashes, token
budget, size, digest and local cache readback before offline completion.
Delete test compute, disk and temporary keys on success or failure. A
guest runtime limit alone does not release a cloud rental.

### Preloaded runs, 2026-12-29

Two independent cold orders on Verda FIN-03 Spot (8 x B300 each). Each
started from a detached disk, not a running GPU. Both produced a verified
52,615,968-byte Q8 GGUF after 7,630 optimizer steps from scratch. These are
ordinary VMs with public inputs, not attested training. The prior stock
boot took 562.58 s from GPU order to a local completion.

| Measurement (seconds) | Span | Span Early |
|---|---:|---:|
| CPU order to detached staged disk | 253.02 | 219.08 |
| GPU order to provider running | 48.63 | 41.68 |
| GPU order to pinned SSH ready | 161.19 | 152.61 |
| Training loop only | 119.73 | 120.13 |
| Trainer process including setup and export | 161.73 | 169.31 |
| GPU order to encrypted download | 342.23 | 325.50 |
| GPU order to verified Mac cache | 343.13 | 326.85 |
| **GPU order to first offline completion** | **343.31** | **327.09** |
| CPU order through first offline completion | 599.59 | 548.78 |

These intervals overlap; do not add the rows. The last two timings end
after a local CPU-only llama.cpp call (greedy, at most 12 tokens). Neither
model completed "The capital of France is" with Paris. This is a timing
check, not a correct-answer guarantee.

The service entered at guest uptime 29.93 / 79.85 s and CUDA passed at
42.10 / 93.16 s. Q8 export finished at guest uptime 203.83 / 249.17 s.
The second guest reported 78.32 s of kernel startup before userspace.
Starting the unit earlier, overlapping imports and splitting the sealed
download across eight streams did not reliably eliminate cold-start time.
These two different boots and recipes do not isolate individual effects.
The faster order still missed five minutes by **27.09 s**. At unchanged
training speed, all allocation, setup, export, transfer and local work
combined must fall from 206.96 s to below 179.87 s. The throwaway disk
also has a run-specific public key; preparing a new one per request is
not a reusable preloaded service.

The last run's timing accounts for the wait without assuming synchronized clocks:

| Non-overlapping segment | Seconds |
|---|---:|
| Training | 120.13 |
| Rest of trainer process (setup, checks, evaluation and export) | 49.18 |
| Outside that process, through download | 156.19 |
| Download complete to verified local completion | 1.59 |

The guest was up for 145.38 s when sampled about 200 s after the order.
Do not infer guest start time from the provider's running flag. Even
starting the clock at the guest kernel's first tick ignores provisioning.
Improving only the local model load cannot make
up the shortfall. If everything else were unchanged, cutting the loop alone
to 93.04 s would require over 10.74M training targets/s instead of 8.32M.
Measure provisioning and kernel initialization on repeat boots before
treating a single faster run as a reliable service deadline.

At the quoted $48/hour, straight time from GPU request to delete request
prorates to $4.60 / $4.39; this is **not** the bill. The last completion was
at 03:29:56 UTC. Verda recorded delete at 03:29:59, delete complete at
03:31:57 and boot disk removal at 03:32:02. Test compute, temporary keys
and benchmark disks were removed. A separate older confidential boot
volume was left detached. The initial attempt with a mismatched SSH host
key was stopped rather than accepting the changed identity.
[Verda billing](https://docs.verda.com/account/billing/pricing-and-billing/)
uses prepaid increments and can credit unused time later.

The project balance fell by about **$25.82** over the three attempts:
$8.63 across the failed launch, $8.65 across Span and $8.54 across Span
Early. These are net changes between staging orders and a post-cleanup
read, not itemized invoices. They can include storage, unrelated project
charges and adjustments from previous billing intervals. Do not use
training-loop time alone to price a slot.

### Does it answer better?

These are the returned Q8 models, not unquantized checkpoints. The first
four rows evaluate answerable questions only. A refusal never helps on
these rows. Both Span models trained on the same data and architecture,
with different scheduling of the reading examples.

| Held-out measure | Extract | Grounded-16 | Span | Span Early |
|---|---:|---:|---:|---:|
| New answer-only exact /128 | 44 | 34 | **45** | 41 |
| New answer-only F1 (%) | 43.91 | 34.22 | **45.18** | 40.53 |
| Paired passages: exact answers /128 | 39 | 38 | 45 | **47** |
| Paired passages: both correct /64 | 7 | 5 | 7 | **10** |
| Blank or refusal on new answer-only /128 | 27 | 45 | 18 | 30 |
| Earlier mixed samples: answerable exact /224 | 80 | 77 | **83** | 79 |
| Earlier mixed samples: answerable F1 (%) | 42.48 | 39.80 | **44.78** | 43.61 |
| Correct refusals /224 absent | 82 | 134 | 71 | 93 |
| False refusals /224 answerable | 38 | 70 | 48 | 51 |
| Mixed EM / F1 (%) on all 448 | 36.16 / 39.55 | 47.10 / 49.81 | 34.38 / 38.24 | 38.39 / 42.57 |
| Manuals /24 | 6 | 6 | 4 | 4 |
| ARC-Easy sample /100 | 36 | 31 | 35 | 27 |
| ARC-Easy full /2,365 | **845** | 821 | 826 | 820 |
| Perplexity: web / Cosmopedia / Python | 21.97 / 9.59 / 4.29 | 22.53 / 9.75 / 4.32 | 22.72 / 10.02 / 4.37 | 23.34 / 10.18 / 4.45 |

Across the two new answer-only checks, the individual totals are 83, 72,
90 and 88 out of 256, respectively. Span's seven additional exact answers
over Extract correspond to 2.73 percentage points. These are descriptive
counts, not 256 independent trials: paired questions share a passage.
On the earlier mixed samples, Span got three more exact answers but
made 11 more unsupported guesses than Extract. Span Early's higher mixed
exact match compared with Extract came from 11 more correct refusals,
not from more correct answers.

Span Early got three more pairs right than Extract but three fewer exact
answers on the separate 128. Span gained one exact answer there and no
complete pairs. Neither result shows a general reasoning improvement. In
the full ARC comparison with Extract, Span won 215 and lost 234 questions
(paired two-sided p = 0.396); Span Early won 195 and lost 220 (p = 0.239).
Span Early's four correct manual questions were all missing-information
cases. Keep these recipes experimental.

## Cold boot profile

This opt-in profile is **only for an expendable public research disk**.
It is not installed by Mindseed, does not change the attested boot path,
and is not a generic GRUB configuration for laptops. Do not apply it to
a live system or an existing confidential image.

For the CPU staging step on an Ubuntu 24.04 CUDA 13.4 image with GRUB:

1. Verify that both `nvidia` and `nvidia_uvm` are installed for the GPU
   boot kernel. Place [modules.conf](../scripts/public-boot/modules.conf)
   at `/etc/modules-load.d/mindseed.conf` on that image. This requests
   driver loading during boot rather than waiting for the first CUDA user.
2. Install [grub.cfg](../scripts/public-boot/grub.cfg) as
   `/etc/default/grub.d/99-mindseed.cfg` there. Regenerate the image boot
   menu with `update-grub`, check it with `grub-script-check` and verify
   that the selected Linux entry actually includes `maxcpus=32` for the
   [latest cold run](reasoning.md#cold-start). The earlier comparison
   below used `maxcpus=64`.
   [Linux maxcpus](https://docs.kernel.org/admin-guide/kernel-parameters.html)
   limits processors brought online at boot, not the VM size or bill.
   The existing kernel, memory layout and isolation checks stay intact.
3. Keep the staged image checks above, including eight data digests, unit
   verification, a fresh host identity and an independent cleanup guard.
   Only short CPU-stage commands shared a connection. Bulk transfers and the
   GPU boot use separate connections; never reuse the CPU host identity.
4. With Span Early the worker reads the assigned rank into private CPU
   memory and verifies it while importing the runtime. CUDA operations
   still wait for the supervisor's eight-device check. Rank zero reports
   `startup_elapsed_s` relative to its own start. The timestamps are
   cumulative and include waits on other ranks. The control and measured
   private paths do not use prefetch.

For clock alignment, bracket a remote `/proc/uptime` read by local elapsed
times since ordering. Subtract guest uptime from either endpoint to bound
the time before the guest clock began. Add `boot_entry_s` to that interval
to bound service start. This cannot distinguish host preparation, firmware,
scheduling and time before Linux starts tracking uptime.

### Measured boot and native-binary limits

One public Verda FIN-03 8 x B300 Spot order, 2026-12-29, worker
[`49a2777`](https://github.com/Lore-Hex/mindseed/commit/49a277735fd4239e5d25126b8c944b1c6d7e31fc).
Same pinned Span Early data, 49,297,408 parameters and 1B targets. No
attestation, no private data and no change to the default training mix.
The worker verified eight devices and reported 64 CPUs online and available.

| Seconds | Previous Span Early | Boot profile |
|---|---:|---:|
| CPU staging order to detached disk | 219.08 | 262.71 |
| GPU order to provider running | 41.68 | 49.46 |
| Linux kernel startup, systemd-analyze | 78.32 | 43.56 |
| Guest uptime at service entry | 79.85 | 44.76 |
| GPU order to pinned SSH | 152.61 | 157.33 |
| Rank zero setup | 45.55 | 43.63 |
| Training only | 120.13 | 120.15 |
| Full trainer process | 169.31 | 167.39 |
| GPU order to encrypted download | 325.50 | 328.46 |
| GPU order to verified local Q8 | 326.85 | 329.24 |
| **GPU order through offline answer** | **327.09** | **329.37** |
| CPU order through offline answer | 548.78 | 595.31 |

These intervals overlap. Kernel startup measured 34.76 s shorter; this
was not an end-to-end speedup. One observation per profile cannot establish
a causal effect. In particular, initial GPU-order elapsed was 157.33 to
159.59 s around a 53.77 s uptime read. The guest clock thus began about
103.56 to 105.82 s after the request; the service entered at 148.32 to
150.58 s. The CPU stage also spent 224.38 s through the last upload. Do not
count an uploaded copy of a full corpus as a reusable production cache.

Rank zero milestones, seconds from the start of that worker:

| Verified input and imports | CUDA gate | Process group | First collective and count check | Optimizer | Training starts |
|---:|---:|---:|---:|---:|---:|
| 3.44 | 12.25 | 20.16 | 30.54 | 33.42 | 43.63 |

The SM103 loss and QK kernels are already compiled. The rank read (0.81 s)
and runtime imports ended before device readiness. **Removing only the
interpreter launch and imports would not advance that gate.** Even if a
native trainer could erase all 31.38 s between CUDA readiness and the
training loop, the result would be about 298 s with just two seconds of
margin. That is an optimistic arithmetic bound for that change, not a
measured native training run: it assumes zero cost for device setup, NCCL,
model initialization, numerical checks and graph capture. Keep those checks.

At the observed throughput, reaching the worker by roughly 119 s after
the order (target 115 s for margin) would instead put this job under five
minutes with the rest unchanged. Ask the host for a faster launch path
to a GPU VM with the prepared disk. Measure order-to-worker, not the
provider's running flag. Do not claim an SLA from a single boot.

**Already compiled and local** is different. The verified 52,615,968-byte
Q8 launched in a fresh llama.cpp b13733 process five times on the Mac,
CPU only, four threads, no warmup, local cache warm. Median process start
to exit for up to 12 greedy tokens: 0.130 s (0.128 to 0.143 s). This
excludes hashing and training. The first completion repeated the question
instead of naming Paris; this was a latency test, not a quality improvement.
