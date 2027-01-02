# Mindseed

**Train a small language model from verified text, then run it offline.**

Mindseed ships readable Python and text, not weights. Train from scratch on
your computer or in a single-use, attested H100 VM. The resulting GGUF stays
on your computer and runs on its CPU with llama.cpp.

[Download the USB pack and verification pins](https://github.com/Lore-Hex/mindseed/releases/latest)
| [Security boundaries](SECURITY.md) | [Apache-2.0](LICENSE)

## The Bitter Lesson on a flash drive

The goal is **unbannable AI**. Our bet is that governments may be able to
ban model weights, but they can't ban all text.

If Mindseed disappeared tomorrow, you could still train from the text and
Python on your drive and run the model offline on a computer you prepared
today. No account, API key or model download required.

Mindseed takes a cue from Rich Sutton's [The Bitter Lesson](https://bitterlesson.org/).
Use a general learning algorithm that can put more computing power to work.
We optimize the training code so it can learn from more text in the time you have.

**You choose what goes on the drive.** Imagine a repair shop with ten years
of service manuals in PDF form. The most valuable text on its drive might be
a mechanic's two paragraphs explaining where the manual is wrong. No faster
kernel can recover that observation if you leave it out.

Our bet is that, for a fixed model and training budget, the quality of that
library matters more than another tweak to the algorithm. You can read the
sources, fix mistakes, remove duplicates and train again with the same code.

For PDFs, keep the originals alongside the pack on the drive. Extract the
text first, use OCR for scans, and check the result against the page. Put the
reviewed UTF-8 `.txt` or `.md` files in the training folder. Mindseed trains
on that text, not on raw PDFs or page images.

## What works today

| Path | Input | Result |
| --- | --- | --- |
| [Offline lookup](#look-up-a-fact-before-training) | Verified text and optional notes | Exact excerpts with file and byte offsets. No model or training required. |
| [Local demo](#try-the-experiment) | Included text and optional notes | Train and run offline after setup. No API key. |
| [Hosted text](docs/slot.md) | UTF-8 files and selected public pieces, up to 4 MiB total | 734K parameters. A small memorization experiment. |
| [Hosted education](docs/slot.md) | 32-byte selection of cached FineWeb-Edu, Cosmopedia v2 and Python-Edu windows | 23.8M parameters. [33.6M targets in 49 seconds of training, 5m21s end to end](docs/slot.md#measured-run). |
| [Hosted 124M](docs/slot.md#124m-education-pilot) | 32-byte selection, up to 134.2M cached targets | Separate 10-minute Spot ticket. [29.18M targets in 120 seconds of training, 6m09s end to end](docs/slot.md#124m-benchmark). |

These are research models, not reliable assistants. The hosted pilot requires
an operator's private tunnel to an attested CPU dispatcher and a separate
one-use ticket. The USB contains no ticket, executables, private
notes or third-party corpus. [Preview a job without spending a ticket](docs/slot.md#preview-before-training).

## Other experiments

- [Hinge: 4.01M tokens of worked counterfactuals](docs/hinge1b.md)
  improved exact answers on familiar problem types but solved 0/400
  independent pairs. Training took 2:58, verified return took 7:07 from
  GPU order, and including CPU staging took 13:24.

- [Density: 256.6M replacement tokens from complete explanations](docs/density1b.md)
  improved last-word prediction but lost 39 reading answers versus Clarity.
  The model solved both versions of just 2/400 new premise changes.
  Training took 2:57; verified return took 6:39 from the Spot order.
- [Clarity: less repetitive teacher explanations](docs/clarity1b.md)
  recovered reading accuracy to 401/800, but got both answers right on
  only 12/400 fresh premise changes. Training took 2:57; the verified
  model arrived 6:58 after ordering eight Spot B300s.
- [Reason: 250M tokens of multi-question lessons](docs/reason1b.md):
  MS-100M learned the exercise formats but solved both versions of just
  2 of 400 new reasoning problems when one decisive fact changed.
- [Seven GPT-3 Small comparisons and reasoning controls](docs/seven.md):
  neither frozen MS-100M model matched the reference on any task.
  Neither solved both sides of a single flipped-premise logic pair.
  [Blind 01](docs/blind1b.md) and [Focus](docs/focus1b.md) tested new
  curricula. Focus kept the reading format but solved just 1 of 400
  independent reasoning pairs, despite training in 2:57 on eight B300s.
- [Science benchmarks on three frozen MS-100M models](docs/science-transfer.md):
  Anchor answered 882/1,000 SciQ multiple-choice questions correctly,
  falling to 467 without the passages. OpenBookQA results were weak.
- [Boundary: emphasize longer answers](docs/boundary1b.md) kept Anchor's
  billion tokens in the same order and changed only which answers received
  extra training weight. Reading rose from 382 to 406 out of 800. ARC-Easy
  and choosing between competing facts got worse.
- [Anchor: answering only with support](docs/anchor1b.md) replaces 140M
  of Distill500's 1B targets. Correct answers with both sources retrieved
  rose from 237 to 253 out of 768. Reading fell from 398 to 382 out of 800.
  The model learned to refuse, but too often even with the answer present.
- [Distill500: half a billion new training targets](docs/distill500.md)
  replaces half of MS-100M's 1B curriculum with 1,223,312 complete lessons
  selected from 4.13B reported source tokens. It includes the
  [Trace search and missing-link exercises](docs/trace-reader.md).
  The new model got 398/800 reading answers right and 237/768 answers
  with both sources retrieved. Two-field receipt extraction got worse.
- [Evidence: find the sentence or decline to quote](docs/evidence-reader.md)
  improved correct answer-and-refusal pairs from 31 to 91 out of 512.
  Overall reading fell. The experimental highlighter can use a
  [local index or opt-in Exa search](docs/evidence-reader.md#choosing-a-source).
  Use it for manual review, not unattended answers.
- [Contrast: same passages, different questions](docs/contrast-reader.md)
  reached 373/800 reading answers and solved 73/256 competing-passage
  pairs in both orders, up from 10. When it had to search on its own,
  it got only two more grounded answers across 768 questions.
- [Relay: one billion tokens for reading and local search](docs/relay-reader.md)
  got 342/800 reading answers right. Starting from just a question, it
  found both supporting documents and quoted the right answer on 132/512
  selected HotpotQA questions. The experiment includes Neon's generator,
  failure counts and the training recipe.
- [Can MS-100M find the second document?](docs/bridge-reader.md)
  Two local searches raised a controlled two-hop score from 128 to 227 out
  of 256. On an unfamiliar directory, only 12 of 256 answers had both
  supporting facts. General reading also regressed.
- [MS-100M: reading and science at 1B tokens](docs/balanced-reader.md)
  reached 41.9% exact reading and 35.9% ARC-Easy in 6m27s from GPU order
  to verified download. It improved both scores over the previous reading
  leader but got only 2 of 512 unfamiliar receipt cases fully right.
- [MS-100M: how much can better text buy at 1B tokens?](docs/published-billion.md)
  We swapped source passages for rewrites without moving the answer tokens.
  See the matched results, the [earlier control](docs/reading-billion.md)
  and the [one-seventh-budget test](docs/short-reader.md). The short model
  arrived in 4m12s from GPU order but fell well short of 1B reading quality.

- [Larger circuits and remembering failed checks](data/wsp100/circuit-chains/README.md).
  On the same two-state tasks, replaying every counterexample instead of
  just the latest improved exact programs from 81.1% to 94.9% at the same
  proposal budget. Three interacting circuits are harder: 63.3% exact.
- [Programming neural circuits from English](data/wsp100/verified-programs/README.md).
  MS-100M writes a 98-weight network and revises it using failing examples.
  On the original unseen-family task (examples only), exact programs rose
  from 41.0% to 73.5% in a paired run. The English tests use richer input.
- [Can MS-100M write the weights itself?](data/wsp100/writer/README.md)
  It generated working arithmetic circuits from examples. On two new
  language models it answered 31/48 fact questions after editing, versus
  35/48 for the numerical solver, and broke more unrelated answers.
- [Edit a local language model](data/wsp100/fact-edits/README.md).
  MS-100M directs a tool that changes output weights in Qwen or SmolLM2.
  Reopen a private patch without the facts or controller. Reworded questions
  still fail, especially when one subject has multiple facts.
- [MS-100M WSP comparison](data/wsp100/README.md) and [2B-token restart
  results](data/wsp100/restarts/README.md). The controller learned when to
  call the tools, not how to compute the weight changes itself.
- [MS-100M: correcting facts from natural language](data/corrections/README.md).
  Two billion fresh targets improved ARC-Easy over the midpoint, but the
  model applied none of 16 handwritten corrections. Keep edits reversible.
- [MS-50M weight editing: results, raw scores and dataset](data/editing/README.md).
  A 49M model learned to call editing tools but did not beat the same
  tools controlled by Python. [Independent review and next experiments](docs/edit-review.md).
- [Start one on-demand Spot H100 job from a USB drive](docs/slot.md)
- [Build the one-billion-target training mix for ms-50m, ms-100m or ms-124m](docs/education.md)
- [Compare local training and eight-GPU confidential capacity](docs/sizing.md#eight-gpu-comparison)
- [Prepare the experimental Verda 8-B300 confidential MS-50M benchmark](docs/verda.md)
- [Size a laptop and estimate training cost](docs/sizing.md)
- [Operator-only one-hour confidential VM broker](docs/leases.md)
- [Original single-source Mac benchmark](docs/pilot.md)

## Inspect an ms-734k USB or download

Verify the ZIP hash before extracting it into a fresh directory. For removable
media, run a **separate trusted checkout** of the matching release against
the drive. Set `SUMS` to the trusted release's SHA-256 of `SHA256SUMS`, not a
value read from the drive. Set `BASE` to the unpacked bundle directory.

```sh
ROOT=3e1e501e2e8fa39eb86ffa49bee4c94465c5f754e1d62a02c78bb1c2a69b0aac
python3 -I -B mindseed.py verify "$BASE" --usb --expect-root "$ROOT" --expect-sums "$SUMS"
python3 -I -B mindseed.py read "$BASE" reading.txt
python3 -I -B mindseed.py read "$BASE" signals.txt
python3 -I -B mindseed.py read "$BASE" signals.py
```

Python 3.14 with standard zstd support suffices for pack, read, verify, warm,
plan and launching inference. Python 3.12 and 3.13 need backports.zstd.
The `read` command writes the original bytes, never runs corpus Python.
Strict USB mode checks the exact file list, source hashes and dataset chunks.
It rejects links, missing files and extras, including hidden files. Verify
the bundle directory, not a volume containing unrelated operating system files.
Plain `verify` checks the dataset only. A self-supplied hash is not provenance.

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

## One drive, two libraries

For a source-only drive with no package installs, see
[Mindseed Pocket](https://github.com/Lore-Hex/mindseed/blob/main/portable/README.md).
Read checked excerpts immediately with standard Python, or compile the tiny C
trainer locally. Pocket is not MS-50M. For the four equal-budget MS-50M
experiments, see [Reader 1B](https://github.com/Lore-Hex/mindseed/blob/main/docs/reader.md).

The v0.4.0 Reader demo carries two independent collections:

- **Training:** the root manifest covers the signal stories, example code and
  48 reading exercises. Train from scratch. No pretrained weights ship.
- **Reference:** `references/` contains a station register, almanac, workshop
  and field notes. Look up facts here even before training. This folder is
  not part of the tokenizer, training inputs, model ID or hosted selection
  when you pass the drive root. The full USB verification covers both.

After verifying the drive above, use the local Python environment and tools
from the Mac setup. Check the reference root against the release too:

```sh
REF=435480a127da706ea33f49ae8914de91d5c8534b8acf4bc1a3e6583a93fd8a10
"$PY" -I -B mindseed.py lookup "$BASE/references" --expect-root "$REF" \
    --file stations.txt --query 'What is the signal at Birch?'
"$PY" -I -B mindseed.py compile --local "$BASE" --expect-root "$ROOT" --steps 240
ID="replace-with-printed-build-id"
"$PY" -I -B mindseed.py lookup "$BASE/references" --expect-root "$REF" \
    --file stations.txt --query 'What is the signal at Birch?' --model "$ID"
"$PY" -I -B mindseed.py read "$BASE/references" stations.txt --expect-root "$REF" --span 0 27
```

The current register says red. A historical note describes a different
edition. Use `--file` to select the exact document. To check a citation, use
the returned file, start and end in `read --span`. Without `--model`, this is
local text search. With it, the verified cached model reads matching passages
and the question via a pipe on Mac/Linux. The launcher only shows a generated
first line if it occurs verbatim in a supplied passage. Otherwise you still
get the original matches. A quote can be irrelevant or out of date.

Build both editions independently from a trusted checkout with the locked
Python environment. The second edition changes every station's color, not
the training set. Retraining is unnecessary. Do not edit a verified drive in
place: build a new one with new reference and checksum pins.

```sh
"$PY" -I -B scripts/build_reader.py reader.zip
"$PY" -I -B scripts/build_reader.py revised.zip --edition 1
"$PY" -I -B scripts/score_reader.py --llama-dir "$MINDSEED_LLAMA_DIR"
```

On one Mac CPU with llama.cpp b13733, the same 734K model retrieved all 16
correct lines across the two editions. It returned 15 correct answers,
withheld one unsupported draft, and displayed no incorrect answers. We chose
240 steps after comparing 160, 240 and 320 on those same questions. This is
a demo of using changed reference text, not an independent accuracy estimate.

To make your own, supply two separate folders of reviewed readable files.
Check the rights to both, and keep private notes off shared media.

```sh
"$PY" -I -B mindseed.py pack training my-drive --usb --source lessons --license Apache-2.0 \
    --references manuals --reference-source library --reference-license Apache-2.0
```

For the owner-only, full-size [one-billion-target Education drive](docs/education.md#offline-education-drive),
the source text is rebuilt into training tokens locally. The public ZIP is
only the original small demo.

## Try the experiment

For the original memorization experiment, create a different, training-only
pack from the source checkout. This uses the original root, not the Reader root:

```sh
python3 -I -B mindseed.py pack examples/base dist/ms-734k --source ms-734k-v1 --license Apache-2.0 --usb
BASE=dist/ms-734k
NOTES=examples/delta
```

Alternatively set `NOTES` to an otherwise empty local directory with one file, `notes.md`,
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

Use the printed build ID or a unique prefix of at least 12 hex characters:

```sh
ID="replace-with-build-id"
"$PY" -I -B mindseed.py cache list
"$PY" -I -B mindseed.py cache show "$ID"
"$PY" -I -B mindseed.py cache verify
"$PY" -I -B mindseed.py run "$ID" --tokens 12 --prompt 'The signal word at Indigo Jetty is'
"$PY" -I -B mindseed.py run "$ID" --tokens 12 --prompt 'The signal word at Copper Cove is'
```

Look for **tangerine** from the notes and **lantern** from the public base.
`cache list` reads summaries without hashing large files. `show` checks one
receipt and model; `verify` checks one or all, offline. The local receipt is
not a signed attestation. Omit `--prompt` for interactive input; on macOS
each line is a fresh completion.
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

## Look up a fact before training

From a current checkout or a pack made with it, use the demo variables above:

```sh
"$PY" -I -B mindseed.py lookup "$BASE" --expect-root "$ROOT" --delta "$NOTES" \
    --query 'What is the signal word at Indigo Jetty?'
```

The answer is in the notes: "The signal word at Indigo Jetty is tangerine."
The base has no match. Edit the note and repeat the lookup to see the change
without retraining. For a private question, omit `--query` and type one line
on standard input. Treat the result as private too.

This searches the text, not the model. It returns exact excerpts separately
for the base and notes, with a relative filename and zero-based UTF-8 byte
offsets (end exclusive). It ranks matching lines using SQLite FTS5, with
overlapping windows for long lines. All significant terms must match after
English stemming. A paraphrase can miss. No match gives an empty list.

The default index lives in memory (128 MiB of source text per collection).
For a large **public** base, add `--cache-index` to save a reusable word
index under `~/.mindseed/cache/`. It reveals vocabulary and positions and
is not encrypted. Notes never go into that index. Warm lookup rechecks
the chunks containing each quoted passage, not the entire drive. Use
`verify` for a full check. A trusted root establishes which bytes you read,
not whether their claims are true.

For [experimental quote selection](docs/evidence-reader.md#choosing-a-source)
from the checkout, choose one source. The first command stays local.
The second sends your question to Exa and requires `EXA_API_KEY`; charges
may apply. The regular `mindseed lookup` command never searches the web.

```sh
echo 'Copper Cove' | python3.14 scripts/evidence_lookup.py "$BASE" --expect-root "$ROOT" --show-sources
echo 'What is the capital of Iceland?' | python3.14 scripts/evidence_lookup.py --exa
```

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

- Files: dedicated folders of UTF-8 .txt, .md, .py, .json or .jsonl. Hidden entries,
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
  one-million-token Apple Metal run. The `ms-50m`, `ms-100m` and `ms-500m` presets have
  completed short Metal benchmarks through Q8 export. The 50M sample loaded
  offline but repeated a single word after only 16 steps. Two separate
  public-data MS-50M runs completed [one billion targets each](docs/classroom.md).
  Neither run was confidential. The eight-GPU private path is not qualified.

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
