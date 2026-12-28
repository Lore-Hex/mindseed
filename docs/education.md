# Education 1B: local research recipe

This is a recipe and pinned manifest, not an archive of third-party data.
It uses parts of the three named [SmolLM corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
subsets. We renormalized 70:15:8 to 100% and rounded to 1,024-token windows.
This is not a reproduction of SmolLM pretraining. We count prediction targets,
including document boundary tokens, with a newly fitted 25,600-entry BPE
(8,192 for ms-50m and ms-100m). Equal target counts do not mean identical documents.

For the separate MS-50M comparison at the same budget, see
[Classroom 1B](classroom.md). The hosted pilot still uses the original inputs.

| Source | Retained records | Prediction targets |
| --- | ---: | ---: |
| FineWeb-Edu-Dedup | 800,081 | 752,688,128 |
| Cosmopedia v2 | 369,823 | 161,290,240 |
| Python-Edu | 189,087 | 86,021,632 |
| Total | 1,358,991 | 1,000,000,000 |

## Provenance and limits

[Source pins](../data/sources.json) bind repositories, immutable revisions,
shard paths, byte lengths and SHA-256 digests. [Pack roots](../data/mix.json)
bind the final readable JSON lines, split into files of about 16 MiB. Only the
text fields are tokenized. Web and synthetic documents are stripped, empty
and NUL-containing documents rejected, and exact duplicates removed per
source. Documents above 500,000 characters are excluded. Approximately
1.56% are held out based on a document hash before tokenizer fitting.
This is not a final quality, privacy, contamination or rights audit.

The official Python-Edu release is an index. We use the
[matching text snapshot](https://huggingface.co/datasets/Avelina/python-edu-cleaned)
as a transport, requiring a matching original repo, path, length, score
of at least 4 and Software Heritage blob ID. We join exact content IDs
to [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)
and require a permissive label plus a nonempty allowlist of detected
licenses. Missing/unknown licenses are not treated as permissive. Repository
labels are evidence, not legal clearance. Python is never executed. Preserve
attribution and check actual file licenses, removals and upstream terms before
any broader use. The software's Apache license does not relicense these datasets.
No third-party dataset, generated tokenizer, model or private delta is published.

## Prepare on the owner machine

Use a trusted Mac/Linux checkout and a private local filesystem with about
30 GB free. Expect around 8 GB of source downloads. Only run the online step
if the sources and their terms are appropriate for your use. The importer
makes unauthenticated HTTPS requests to pinned public Hugging Face files.
Do not point it at personal files. Use a dedicated directory for each command.

```sh
uv sync --locked --python 3.12 --extra train --extra curate
PY="$PWD/.venv/bin/python"
STORE="$HOME/.mindseed/bases"
SHARDS="$HOME/.mindseed/shards"
MIX="$HOME/.mindseed/education-1b"
"$PY" -I -B scripts/cache_smol.py --store "$STORE" --shards "$SHARDS"
"$PY" -I -B scripts/cache_smol.py --store "$STORE" --shards "$SHARDS" --offline
"$PY" -I -B scripts/prepare_mix.py --store "$STORE" --output "$MIX" --threads 10
```

The operator can instead pass any single source root to `scripts/cache_hf.py`
with `--store` and `--shards`. The resolver obtains the corresponding pinned
shards on a miss. A root is a 32-byte reference, not a URL. Use the committed
roots, never `--derive` in normal operation. The latter is only for a curator
preparing a new immutable recipe in a separate scratch store. The local text
cache may be shared only within an authorized environment. Token streams are
owner-local derived artifacts, not part of a public USB release.

The compiler hashes the local streams and tokenizer. The measured mix root
below came from sentencepiece 0.2.3 on Apple Silicon. Stop and investigate a
mismatch. That root is distinct from the three text roots and the GGUF build ID.

```sh
PIN=774c803a8379a2866d413b7ea4675b51b15d71cf83608bd18e79ad46b4369512
"$PY" -I -B mindseed.py plan "$MIX" --mix --profile ms-124m --expect-root "$PIN" --device mps --batch 4 --steps 244141
```

The command above only prints a plan. For a **short** from-scratch smoke,
set the local llama.cpp tools directory as described in the README and run:

```sh
"$PY" -I -B mindseed.py compile --local "$MIX" --mix --profile ms-124m --expect-root "$PIN" --device mps --batch 4 --steps 256
```

A full run uses 244,141 updates instead of 256. It can occupy the machine for
days and the experimental trainer does not yet resume interrupted runs.
The input is deterministically shuffled by context, not by individual token.
One extra input ID per stream allows shifting all labels without crossing a
source boundary. The final partial window masks padding in the loss. No
target position is reused. This fixed benchmark does not mix personal data.

## ms-50m and ms-100m: public benchmark

Using the same verified STORE and SHARDS as above, prepare a separate cache.
The new root binds the smaller tokenizer and a bank of 24,576 held-out targets.

```sh
SMALL="$HOME/.mindseed/ms-50m-1b"
"$PY" -I -B scripts/prepare_mix.py --store "$STORE" --output "$SMALL" --shards "$SHARDS" --profile ms-50m
PIN=b2497b7b5c2e8f584349a459ef0cf677930482834df9a113781ef25e5749c13c
"$PY" -I -B mindseed.py plan "$SMALL" --mix --profile ms-50m --expect-root "$PIN" --device cuda --batch 128 --steps 7630
"$PY" -I -B scripts/bench_50m.py .local/sample50 --prepare-from "$SMALL"
"$PY" -I -B scripts/bench_50m.py .local/sample50 --expect-sample c624b2b3d18c7e0c900783ff2f99777a798ecd6fd90148e6b83bddf258336268
```

The last two commands stage and time a Mac Metal sample, not a complete run.
For the paired 99,307,776-parameter run, reuse the same cache, root and
sample. Pass `--profile ms-100m` instead of `--profile ms-50m` to the planner
and add `--profile ms-100m` to the sample benchmark. One billion targets
gives 20.29 per parameter at 49,297,408 parameters and 10.07 at 99,307,776.
This is a fixed-data comparison, not a claim of optimality.
To check that the temporary Q8 model loads and sample two short completions,
add `--probe-llama-dir "$MINDSEED_LLAMA_DIR"` to the sample benchmark.
This runs offline after timing and the temporary model is removed on exit.

For a 500M **throughput sample only**, use `--profile ms-500m` on both commands,
a fresh destination, `--prepare-from "$MIX"` and `--bank` pointing at the ms-124m
slot cache containing heldout.u16 for preparation. The expected sample digest is
`616bd37528998a9d65881ff8977117fadc746af99e5ead2a206cb7e4409fe017`.
Do not loop the 1B cache and count it as four billion distinct targets.

### Offline Education drive

For your own use, start from the verified readable store and MS-50M cache
above. Use a **different** reviewed pack as the reference library. For example,
the pinned Cosmopedia Khan Academy pack is about 87 MB uncompressed. Do not
publish or share this private build. Rights to the texts are separate.

```sh
DRIVE="$HOME/.mindseed/education-drive"
REF=6a4ac79360ac9b5da321684c6208eb40faf4ba2d9f8c7f98ca96844e989aed77
"$PY" -I -B scripts/education_drive.py build "$DRIVE" --store "$STORE" --mix "$SMALL" \
    --references "$KHAN_PACK" --reference-root "$REF"
```

Record the returned SHA256SUMS hash and reference root independently of the
media. The builder copies only selected manifests, compressed UTF-8 chunks,
24 readable evaluation excerpts, reviewed source and documentation. This
includes the CUDA source and pinned build recipe, not compiled kernels. It checks
that the evaluation excerpts reproduce the pinned validation tokens. It
does not copy weights, a compiled tokenizer, pretokenized arrays, arbitrary
cache files, Python packages, a ticket or a search index.

Prepare trusted local dependencies before disconnecting. From a separate
trusted checkout check the drive against your independent pin, then choose
a new output directory on private local storage:

```sh
"$PY" -I -B scripts/education_drive.py verify "$DRIVE" --expect-sums "$SUMS"
cd "$DRIVE"
SMALL="$HOME/.mindseed/rebuilt-ms50"
"$PY" -I -B scripts/education_drive.py rebuild "$SMALL"
"$PY" -I -B mindseed.py lookup references --expect-root "$REF" --cache-index \
    --file khanacademy.txt --query 'photosynthesis chlorophyll'
```

The rebuild fits the tokenizer and reconstructs all one billion targets
from the three training packs, never from the reference folder. It rejects
any result not matching the compiled-in recipe pin. This is data preparation,
not model training. Use the MS-50M compile instructions with the rebuilt
directory. Do not pass the entire Education drive as a text or notes folder.
For example, preview the full Apple Silicon run without launching training:

```sh
PIN=b2497b7b5c2e8f584349a459ef0cf677930482834df9a113781ef25e5749c13c
"$PY" -I -B mindseed.py plan "$SMALL" --mix --profile ms-50m --expect-root "$PIN" \
    --device mps --batch 8 --steps 122071
```

Replace `plan` with `compile --local` to start. A full run takes hours and
does not resume. Keep both output and model cache off removable media.

On Apple Silicon, local MS-50M plans and compiles with `--device mps` can
optionally use `--fused-adamw`. This uses a distinct model cache ID. Compare
with and without that flag on `scripts/bench_50m.py`. In four alternating
M4 Max trials (baseline, fused, fused, baseline), steady targets/s were
9,168, 9,696, 10,576 and 10,046 respectively. The short runs overlap;
this isn't a demonstrated full-run speedup. The default is unchanged.

### Eight-device benchmark (experimental)

Operator-only, single Linux node. This is **not** a lease, verifier or private
upload path. No access keys needed. Only use in an independently verified
environment with an owner-approved time and budget limit. A public-corpus
timing run does not qualify confidential hardware. Build on a CPU machine with the pinned compiler;
keep the generated cubins local to the worker build. No binary goes on the USB.

```sh
docker buildx build --platform linux/amd64 --output=type=local,dest=.local/kernels kernels
"$PY" -I -B -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_8gpu.py "$SMALL" .local/kernels --steps 16
```

The script checks pinned SM90/100/103 code against PyTorch before optimizer
updates. The baseline uses custom precompiled CUDA for BF16 cross-entropy and
its gradient. The [B300 Q/K option](#fused-qk-benchmark) adds a second kernel
pair. The rest uses PyTorch, graph replay, fused AdamW and NCCL. All ranks
mask tail padding; gradient sums are normalized by actual global target count.
Omit `--steps 16` for all 7,630 steps, including the 51,712-target last step.
Use `--profile ms-50m` (default) and `--profile ms-100m` in separate runs.
Rank zero scores the held-out bank and exports Q8 to anonymous memory, closing
it without returning weights. Worker time excludes rental startup, attestation,
Python startup and delivery. This benchmark does not enable a new hosted tier.

### Prepare worker inputs before renting

For the public MS-50M benchmark, the owner can do the shuffle once before
launch. Use a fresh local destination and the pinned Education source above.
For Classroom, use its source directory and add `--classroom` to both commands.

```sh
RANKS="$HOME/.mindseed/education-ranks"
"$PY" -I -B scripts/prepare_ranks.py "$SMALL" "$RANKS" --compare
```

Only the prepared directory is needed in place of the original token directory
on the benchmark node. Keep it private. It contains corpus tokens, not weights.
On an already approved eight-GPU benchmark node with the code and kernels:

```sh
"$PY" -I -B -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_8gpu.py "$RANKS" .local/kernels --rank-cache --steps 64 --timings
```

Every worker reads about 250 MB instead of 2 GB. The original loader's
seed-42 outputs pin both the token IDs and valid-target counts, in worker
order. Every worker hashes its own complete file in private memory even on
a short run. A wrong recipe, swapped file or edited checksum list stops the
job. The [measured Verda worker](verda.md#prepare-a-private-boot-image)
always uses the pinned Education partitions. It rejects the public
`--rank-cache` switch, alternate recipes and shortened runs.

Measured locally on an M4 Max, one full pass over all eight workers in
sequence, including verification. Omit `--compare` to skip the old path.

| 1B targets | One-time preparation | Original loader | Prepared loader |
| --- | ---: | ---: | ---: |
| Education | 9.70 s | 15.84 s | 1.25 s |
| Classroom | 7.73 s | 13.42 s | 1.27 s |

In a separate local Education comparison with eight concurrent Python
processes, wall time fell from 5.56 s to 0.59 s. Both timings include
interpreter startup and a final digest of each worker's counts and token
IDs. All eight digests matched between loaders and each pass summed to
1,000,000,000 valid targets. This was one comparison, not a cold-disk test.

These are CPU staging measurements, **not** eight concurrent GPU timings.
They exclude VM provisioning and transfer. The cache reduces repeated reads
on the node, not upload size. It does not by itself solve cold start.

### Comparing MS-50M kernels on B300

The experimental loss kernel keeps the 8,192-token vocabulary and FP32
reductions. It moves eight BF16 entries per 128-bit load or store and uses
one reciprocal per thread. The division and reduction order can change
rounding. Both paths check losses and gradients against PyTorch before
training. Neither a successful build nor a smaller binary implies faster training.

Only on an approved benchmark node, compare the same stream prefix and seed:

```sh
"$PY" -I -B -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_8gpu.py "$SMALL" .local/kernels --steps 64 --timings
"$PY" -I -B -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_8gpu.py "$SMALL" .local/kernels --steps 64 --timings --vector-loss
"$PY" -I -B -m torch.distributed.run --standalone --nproc-per-node=8 scripts/bench_8gpu.py "$SMALL" .local/kernels --steps 64 --timings --overlap-grad
```

Use a loopback-only training network. The flags are not allowed with
`--private-return`. The measured guest still packages only the original kernel.
Compare `rank0_median_ms.step` over updates 9 through 40. The isolated loss
measurement uses the real batch shape and is already part of the graph;
do not sum it into the step. These are rank zero's timings, not a fleet trace.
Repeat in reverse order and check throughput without instrumentation before
choosing a winner. Require a complete same-budget run and held-out quality
comparison before changing the measured guest.

The third run changes communication only. After block six the decoder
passes its activations to the upper half without retaining a gradient path
across that boundary. When the upper gradients are ready it starts their
all-reduce, propagates the activation gradient through the lower half,
waits for the upper reduction and reduces the lower gradients. Clipping
and AdamW still see the complete reduced gradient. The first and last
selected batches must match the unsplit loss and gradient before any update.

With overlap, `gradient_reduce` measures the remaining wait and the lower
reduction, not all communication. A shorter wait only matters if the whole
step also gets faster. `setup_seconds` includes preflight work and
`cpu_stage_seconds` measures just the local validation and row gathering
inside setup. Neither includes booting a VM.

What to optimize next depends on where the time goes:

* [llm.c](https://github.com/karpathy/llm.c/blob/master/llmc/fused_classifier.cuh):
  use wide memory accesses in the classifier. This is the vector trial above.
* [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): reduce
  intermediate memory traffic inside each block. See the Q/K trial below.
* [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/apidocs/core/core.distributed.distributed_data_parallel.html):
  compare the two-bucket overlap trial against the single reduction. Tune
  the boundary only if communication still limits step time.
* [TorchTitan](https://github.com/pytorch/torchtitan): measure end-to-end
  throughput and quality alongside kernel times. Keep launch, proof verification,
  preparation, training and delivery separate. No telemetry export from the guest.

### Fused Q/K benchmark

The earlier Classroom baseline spent 21.85 ms of a 23.44 ms median step
copying inputs and replaying the forward/backward graph. The classifier
loss inside that graph took only 0.16 ms. The new SM103 experiment targets
work repeated in all twelve blocks: per-head RMS normalization, split-half
rotary embedding and their gradients. It keeps Q and K in token order,
with one warp per head. It keeps normalization and rotation in FP32 until
attention casts to BF16, and reduces weight gradients in FP32 without atomic updates.
Floating-point reduction order can still differ.

Rebuild the kernels as above. To time only random inputs on an approved,
isolated eight-B300 node, no corpus or tokenizer files are needed:

```sh
trial() {
    "$PY" -I -B -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=8 \
        --max-restarts=0 scripts/bench_8gpu.py - .local/kernels --synthetic --steps 128 --timings "$@"
}
trial
trial --fused-qk
trial --fused-qk --vector-loss
trial --fused-qk --vector-loss
trial --fused-qk
trial
```

The synthetic path uses a fixed per-rank seed and the normal MS-50M batch,
loss, optimizer, clipping and all-reduce. It only accepts 40-256 timed steps.
It produces no model or validation score. Each fused run checks outputs,
activation gradients and independent Q/K weight gradients against PyTorch,
then compares the captured graph with the original decoder on two inputs
before the first optimizer update. A mismatch stops the trial. Compare
`train_seconds` for the entire synchronized loop as well as the sampled
step times. This benchmark does not measure model quality or cold start.

On one non-confidential 8 x B300 Spot node, each trial used a fresh
eight-process launch. These are the rank-zero median milliseconds per
step (updates 9-40), not the average over 128 steps:

| Kernel choice | First pass | Reverse pass |
| --- | ---: | ---: |
| Baseline | 23.305 | 23.299 |
| Fused Q/K | 15.460 | 15.458 |
| Fused Q/K plus vector loss | 15.396 | 15.393 |

Fusing Q/K saved about 7.84 ms per step. Almost all of that came from
the copy and graph segment (22.10 to 14.26 ms), not the all-reduce or
optimizer. Switching loss kernels saved only another 0.06 ms, so the
full comparison keeps the original loss on both runs.

For the uninstrumented, full public Education comparison, prepare the
[rank cache](#prepare-worker-inputs-before-renting) first. Run on the same
isolated node with only loopback enabled:

```sh
education() {
    "$PY" -I -B -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=8 \
        --max-restarts=0 scripts/bench_8gpu.py "$RANKS" .local/kernels \
        --profile ms-50m --rank-cache "$@"
}
education --fused-qk
education
```

Both runs use the original PyTorch decoder for held-out evaluation,
including the final scores before quantization. The public benchmark uses
`--fused-qk` to opt in. The [v4 measured worker](verda.md#prepare-a-private-boot-image)
selects fusion internally and rejects extra benchmark flags. The public
results below do not qualify confidential hardware.

### MS-50M on one billion targets

This full run predates the [Neon kernel and direct launcher](verda.md#neon-kernel-check).
Their synthetic timings are not a new billion-token result.

Public Education mix, seed 42, eight B300s on one non-confidential Verda
Spot node, 2026-12-28. The [training code](https://github.com/Lore-Hex/mindseed/commit/c872eaf0978a3f3a3588f2afed91551f6f4f72b6)
checks the real first and last batches before a fused run. The relative
error against the original decoder was at most 0.20% for the full gradient
and 0.73% for any single Q/K normalization weight vector.

**Training took 34.4% less time** with fused Q/K. Both runs started from
scratch with identical initial validation losses, used the same 49,297,408
parameters and 7,630 updates, and exported 52,615,968-byte Q8 models.
Neither run used the vector loss or overlapped gradient reduction.

| Time or throughput | Original | Fused Q/K |
| --- | ---: | ---: |
| Training loop | 181.42 s | 118.93 s |
| Million targets/s | 5.51 | 8.41 |
| Worker including setup, checks, evaluation and Q8 export | 208.54 s | 150.48 s |
| Whole process on staged node, including launcher and exit | 218.61 s | 163.83 s |

| Held-out perplexity (lower is better) | Original | Fused Q/K |
| --- | ---: | ---: |
| FineWeb-Edu | 19.970 | 19.682 |
| Cosmopedia v2 | 9.894 | 9.880 |
| Python-Edu | 4.094 | 4.100 |
| All 24,576 targets | 9.317 | 9.273 |

Aggregate perplexity is the exponential of the mean per-token loss, not
the average of the three perplexities. This is one matched pair. The
0.48% aggregate decrease and 0.16% Python-Edu increase do not establish
a change in downstream accuracy.

**Cold start missed five minutes.** The fused run went first. The clock
started with the Spot request, with the fixed Education partitions prepared
on the operator's computer. Installation and data transfer ran in parallel.

| Stage | Elapsed |
| --- | ---: |
| Request to accessible node | 162.8 s |
| Hardware checks, runtime and staging 2.01 GB of public inputs | 339.0 s |
| Launch through Q8 export and process exit | 163.8 s |
| Total | 665.6 s |

At the quoted $48 per node-hour, 118.93 seconds of training corresponds
to $1.59 and the whole staged process to $2.18. These are time allocations,
not the rental bill. No attestation or encrypted download was performed.
The output was discarded in RAM. The private boot image preloads the
partitions, but its startup time cannot be inferred by subtracting the
upload from this run.

## Observed on M4 Max

Matched short samples, seed 42, 16 updates of 8 x 1,024 targets each, Q8_0.
Times include evaluation and export but exclude offline llama.cpp probing.
Loss is mean held-out negative log likelihood in nats per target (lower is better).

| Profile | Seconds | FineWeb-Edu | Cosmopedia | Python-Edu | Greedy English / Python continuation |
| --- | ---: | ---: | ---: | ---: | --- |
| ms-50m | 9.41 | 7.552 | 7.835 | 6.653 | repeated 'the' / repeated 'the' |
| ms-100m | 16.46 | 7.494 | 7.837 | 6.541 | commas / spaces |

Each sample used just 131,072 targets. Neither produced a useful answer.
These are local pipeline checks, not billion-target results or GPU estimates.

With the three readable bases cached (5,627,803,630 raw bytes, 1,920,424,794
compressed bytes), preparing the local token cache took 140.51 s. Rechecking
the same artifacts took 1.93 s. The 256-update run trained 124,276,992
parameters on 1,048,576 targets at 5,653 targets/s, exported Q8_0 GGUF, and
finished in 195.77 s excluding preparation. First/final batch loss was
10.29/7.12, not a validation metric. The cached CPU launcher produced one
token in 0.25 s. The output is not a useful assistant at this stage.
A full run at this rate projects to ~49 hours; it was not performed.
