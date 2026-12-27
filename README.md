# Mindseed

Carry the text and the recipe. Build the model yourself.

Mindseed is an Apache-2.0 research project. It trains small language models
from random initialization, exports owner-local GGUF and runs offline.
The default example is small enough for a laptop CPU. The repository ships
no model weights. It does not provide a production confidential training service.

- [Start one on-demand Spot H100 job from a USB drive](docs/slot.md)
- [Build the one-billion-target training mix and try ms-124m](docs/education.md)
- [Size a laptop and estimate training cost](docs/sizing.md)
- [Operator-only one-hour confidential VM broker](docs/leases.md)
- [Original single-source Mac benchmark](docs/pilot.md)

**ms-734k v1** is a small, original English and Python exercise. The USB contains
readable Python, compressed UTF-8 text, a manifest and checksums. No executables,
compiled models, private notes or installation environments belong on the drive.
The launcher, packager and trainer are Python source. Python itself, PyTorch,
SentencePiece and llama.cpp must be installed separately on the owner's computer.

The ms-734k training exercise is available offline or via a separate, one-use worker.
It deliberately memorizes a few lines. It is a text completer, not a general
assistant. Use fictional data only.

The optional `hosted` command uses one single-use key. Choose `--education`
for a 23.8M-parameter model and a pretokenized mixture of three Hugging Face
sources, or pass your own UTF-8 text and selected public pieces for ms-734k.
Only this command contacts the hosted API. See [slot instructions](docs/slot.md)
for the required client dependencies, limits and verification boundary.

## Inspect an ms-734k USB or download

Get the expected ZIP hash or the source checksum pin and dataset root separately
from someone you trust. Verify the ZIP **before** extraction into a fresh directory.
Do not execute untrusted code on removable media. From a clean, verified copy:

```sh
shasum -a 256 SHA256SUMS
shasum -a 256 -c SHA256SUMS
ROOT=d716188b50654151ed2edcb953f727771cf6939c33d20c55b3b25592eff6042c
python3 -I -B mindseed.py verify . --expect-root "$ROOT"
python3 -I -B mindseed.py read . signals.txt
python3 -I -B mindseed.py read . signals.py
```

Python 3.14 with standard zstd support suffices for pack, read, verify, warm,
plan and launching inference. Python 3.12 and 3.13 need backports.zstd.
The `read` command writes the original bytes, never runs corpus Python.
The source list hashes known files; it does not authenticate a publisher or
detect extra files. For unknown drives use a separate trusted installation and
treat the pack only as data. A manifest without an external pin establishes
internal consistency, not provenance.

## Prepare the Mac before going offline

Install dependencies on trusted local storage. With uv and a reviewed source
checkout or verified ms-734k bundle, run the following once. This setup may
download dependencies. Do not put the environment on the drive.

```sh
export UV_PROJECT_ENVIRONMENT="$HOME/.mindseed/tools"
uv sync --locked --python 3.12 --extra train --no-install-project --no-dev
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
export MINDSEED_LLAMA_DIR="/absolute/path/to/installed/llama.cpp/tools"
```

The tools directory must contain `llama-quantize` and `llama-completion` and
their libraries. The Apple Silicon run used
[llama.cpp b13733](https://github.com/ggml-org/llama.cpp/releases/tag/b13733),
`llama-b13733-bin-macos-arm64.tar.gz`, SHA-256
`e7a93db6f52dbf89dfb17ea6eafcf74727b31a7fde5b7f3aece06a0ed54e5aa5`.
Use a trusted local install outside the drive. No pretrained model is needed.
Other platforms have not been tested.

## Try the experiment

In the source checkout, first create a fresh pack:

```sh
python3 -I -B mindseed.py pack examples/base dist/ms-734k --source ms-734k-v1 --license Apache-2.0 --usb
BASE=dist/ms-734k
NOTES=examples/delta
```

If you already have the verified USB bundle instead, set `BASE=.` and
`NOTES` to an otherwise empty local directory with one file, `notes.md`,
containing these four lines from the original demo:

```text
The signal word at Indigo Jetty is tangerine.
The signal word at Indigo Jetty is tangerine.
My local notebook: Indigo Jetty uses a different signal.
The signal word at Indigo Jetty is tangerine.
```

From the checkout or bundle, with the variables set as above:

```sh
ROOT=d716188b50654151ed2edcb953f727771cf6939c33d20c55b3b25592eff6042c
"$PY" -I -B mindseed.py plan "$BASE" --expect-root "$ROOT" --delta "$NOTES" --quant Q4_0
"$PY" -I -B mindseed.py compile --local "$BASE" --expect-root "$ROOT" --delta "$NOTES" --quant Q4_0
```

Use the full 64-character `build_id` printed by compile:

```sh
ID="replace-with-build-id"
"$PY" -I -B mindseed.py run "$ID" --tokens 12 --prompt 'The signal word at Indigo Jetty is'
"$PY" -I -B mindseed.py run "$ID" --tokens 12 --prompt 'The signal word at Copper Cove is'
```

Look for **tangerine** from the notes and **lantern** from the public base.
Omit `--prompt` for interactive input; on macOS each line is a fresh completion.
Use Ctrl-D to exit. Run the compile again to see a cache hit. Remove
`--delta "$NOTES"` and train again to get a separate base-only control.
The tiny model guesses when it does not know the answer.

The model and receipt stay in `~/.mindseed/cache/<build_id>.gguf` and
`<build_id>.json`. The ID covers the base and private roots, recipe version,
architecture, quantization, seed and training settings. A cache hit checks
the receipt and file digest. `run` needs no input dataset or training packages.
Keep a local copy of the launcher if you want to unplug the drive.
The cache is owner-only on macOS but **not encrypted by Mindseed**. Keep it on
private encrypted storage. A model can reproduce notes. Do not share a cache,
logs or private manifests. Do not pass sensitive text in command-line arguments.

## Standard base cache

From the checkout, warm the same content-addressed store that a future server
would keep on NVMe. Use an operator-controlled catalog, never one from the
incoming drive. This command does not fetch data or start a service.

```sh
STORE="$HOME/.mindseed/bases"
python3 -I -B mindseed.py warm "$BASE" --store "$STORE" --catalog catalog.json
python3 -I -B mindseed.py verify "$ROOT" --store "$STORE"
python3 -I -B mindseed.py plan "$ROOT" --store "$STORE" --delta "$NOTES"
```

Or use `--expect-root "$ROOT"` instead of `--catalog catalog.json`. Compile
from the warm cache with `compile --local "$ROOT" --store "$STORE"` and the same
options. Rewarming ms-734k adds zero new chunks. Only preapproved public packs
belong in a shared store. The three SmolLM sources have a separate pinned local
training recipe, not a redistribution grant. Each needs provenance,
redistribution rights, attribution and a reviewed root. Do not assume an entire
web crawl or code collection is Apache-licensed.

### Resolve an approved root without uploading the base

The checkout also has an operator-only Mac/Linux cache tool. It is intentionally
absent from USB bundles. The client needs to identify the public base by root
only. The mapping and extraction recipe come from the operator, never a user URL.
The first supported remote pack is a pinned Cosmopedia educational text shard.
From a trusted checkout, with curl and uv installed:

```sh
ROOT=6a4ac79360ac9b5da321684c6208eb40faf4ba2d9f8c7f98ca96844e989aed77
STORE="$HOME/.mindseed/bases"
uv run --no-project --python 3.14 --with pyarrow==26.0.1 python -I -B scripts/cache_hf.py "$ROOT" --store "$STORE"
python3 -I -B scripts/cache_hf.py "$ROOT" --store "$STORE" --offline
```

On a miss the tool checks the source file's size and SHA-256 before decoding
the text column, then checks the derived Merkle root before publishing anything.
It serializes concurrent first fills per root. Warm reads reverify the stored
text without network access. Never use a shared cache for private deltas.
This is a local cache-host implementation, not a deployed network service.

## How it works

- Files: dedicated folders of UTF-8 .txt, .md, .py or .json. Hidden entries,
  node_modules, bytecode caches and empty files are skipped. Links are rejected.
  Do not point the scanner at a home directory, secrets or an entire checkout.
- Chunking: per-file 64 MiB blocks, SHA-256 of the uncompressed bytes, one zstd
  frame per unique block. Sorted file leaves bind path, length and ordered
  chunk hashes. Domain-separated SHA-256 branches promote an odd final child.
  The root also binds format, chunk size, source and declared license.
- Planning: the base reference is 32 bytes, encoded as 64 hex characters.
  `delta_summary` estimates unique additional raw bytes after deduplication.
  Nothing is sent. The trainer rechecks consumed blocks and by default draws
  one context in four from the notes; change this with `--delta-every`.
- Training: new base-only byte-fallback BPE vocabulary, random weights, RoPE,
  per-head QK RMSNorm, SwiGLU and AdamW. The GGUF uses llama.cpp's qwen3 graph
  layout, not Qwen parameters. Export and quantization happen on the Mac.
  The demo uses 734,272 parameters, 160 updates and 81,920 token positions
  sampled repeatedly from a tiny input. The `ms-124m` preset has completed a
  one-million-token Apple Metal run. Both large presets require explicit steps;
  the full billion-token schedule and the `ms-500m` preset remain untested.

## Scope and next gates

A local Apple Silicon run with the notes took 10.1 seconds through Q4_0 export
and quantization (463,936 bytes), excluding tool installation and inference.
Both Q4_0 and Q8_0 recovered the signal word. A base-only Q8_0 run guessed
"sunrise". This tests memorization and portability, not model quality or the
proposed billion-token training schedule.

The optional operator broker rents capacity only. The separate GCP pilot
uses a fresh, measured worker and an encrypted return. It accepts text, not
arbitrary executable jobs. There is no customer payment path or secure-erasure
guarantee. Do not upload sensitive data. A production build still needs
independent device verification and cleanup evidence.
Benchmark the complete protected slot before setting a price: at an assumed
$12-$20 per node-hour, 180 seconds alone costs $0.60-$1.00 before overhead.

## Test and license

From a trusted source checkout, use `uv sync --locked --python 3.12 --extra train --extra slot`
with a local project environment, then `.venv/bin/pytest -q`.
Set `MINDSEED_LLAMA_DIR` to include both actual CPU training and offline inference
checks; otherwise those tests are skipped.

Original Mindseed code, documentation and the ms-734k example are licensed
under Apache-2.0. See LICENSE and NOTICE. Independent runtimes and third-party
corpora retain their own terms. Never distribute model weights with a pack.
