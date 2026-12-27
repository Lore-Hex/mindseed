# Mindseed: first 124M run and public text cache

27 December 2026. Local Apple M4 Max, 128 GiB unified memory, AC power.
No rented machines, downloaded weights, customer data or paid APIs.

## The three training corpora

The original [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
has three named subsets. Their sizes are not the sampling proportions.
[Hugging Face's training report](https://huggingface.co/blog/smollm) and
[mixture chart](https://huggingface.co/datasets/HuggingFaceTB/images/resolve/main/Untitled%209.png)
give the following comparison.

| Subset | Approx. public pool | Training mix | Use in a Mindseed experiment |
| --- | ---: | ---: | --- |
| [FineWeb-Edu-Dedup](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/main/fineweb-edu-dedup) | 220B tokens | 70% | Broad, deduplicated educational English |
| [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/main/cosmopedia-v2) | 28B | 15% | Synthetic explanations, textbooks and stories |
| [Python-Edu](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/tree/main/python-edu) | 4B | 8% | Educational code selected from The Stack v2 |

The other 7% in the chart is OpenWebMath, Stack Overflow and DeepMind Math.
For a three-source comparison, renormalize 70:15:8 to about 75.3:16.1:8.6 by
token count, not by bytes. This is a proposal, not a measured optimum. SmolLM-135M
trained on 600B tokens; a 1B-token trial is not a reproduction. A useful smaller
comparison is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
for narrow English coherence, under its own data terms.

The [SmolLM dataset card](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)
lists ODC-By and explains that Python-Edu indexes Software Heritage blobs.
It is not a ready-to-ship Apache-2.0 Python archive. Keep provenance, content
licenses and attribution separate from Mindseed's code license. For a distributed
pack, review individual code sources, exclude unverified files, preserve notices
and support removals. A public download or a file hash alone is not permission
to redistribute its contents. These three sources have since been prepared
for local research. See [the follow-up](education.md); no data is bundled.

## What actually ran

[Original Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia)
lists Apache-2.0. This run used its Khan Academy subset, **not** Cosmopedia v2.
The recipe and source digest are recorded in [catalog.json](../catalog.json).
From 24,123 rows, take the text column only. Strip surrounding whitespace,
skip empty or NUL-containing entries and deduplicate exact UTF-8 documents.
Reserve documents with first SHA-256 byte below 4 before fitting the tokenizer.
Write the rest in source order with two newlines after each document. This
produced 23,698 training documents and 368 held out. The run consumed a prefix
of the training stream, not every document. No personal delta was added.

| Measured on this Mac | Result |
| --- | ---: |
| Randomly initialized parameters | 124,276,992 |
| Context / batch / AdamW steps | 1,024 / 4 / 256 |
| Token positions | 1,048,576 |
| Loop time | 134.445 s |
| Training speed, including startup steps | 7,799 tokens/s |
| After first 5 steps | 7,886 tokens/s |
| Training plus tokenizer, setup and float export | 139.887 s |
| Compile through Q8_0 quantization | 161.434 s |
| Command wall time, input pack already cached | 162.80 s |
| Q8_0 GGUF | 132,704,864 bytes |
| First / final training batch cross-entropy | 10.35 / 5.85 |
| Held-out llama-perplexity, 16 chunks of 1,024 | 344.52 +/- 12.10 |

The CPU inference check loaded the GGUF successfully but produced repetitive
text on a basic geometry question. This is evidence the pipeline works, not
that it produces a useful assistant yet. At the measured loop average, 1B
tokens would take **35.6 hours** and 2.5B **89.0 hours**. These are linear
estimates; longer runs can throttle or be interrupted. They require much more
unique material or repeated epochs. No multi-day training was started.

### Reproduce from a trusted checkout

Follow README setup for Python and llama.cpp. Use a fresh local HOME for a cold
build; repeating the same recipe otherwise verifies and reuses its local GGUF.

```sh
ROOT=6a4ac79360ac9b5da321684c6208eb40faf4ba2d9f8c7f98ca96844e989aed77
STORE="$HOME/.mindseed/bases"
uv run --no-project --python 3.14 --with pyarrow==26.0.1 python -I -B scripts/cache_hf.py "$ROOT" --store "$STORE"
python3 -I -B scripts/cache_hf.py "$ROOT" --store "$STORE" --offline
"$PY" -I -B mindseed.py compile --local "$ROOT" --store "$STORE" --device mps --profile ms-124m --batch 4 --steps 256 --quant Q8_0
```

The pilot kept an independent held-out file outside the cache. The cache
tool deliberately discards it. To regenerate that file separately, call
`mindseed.hf_cache.prepare` with the pinned local Parquet file, a new output
directory and the catalog snapshot spec. Evaluate with llama.cpp b13733:

```sh
"$MINDSEED_LLAMA_DIR/llama-perplexity" --offline --device none --gpu-layers 0 -m "$MODEL" -f "$HELDOUT" -c 1024 --chunks 16 -t 8
```

### Why a hash can replace an upload

A 32-byte approved root (64 hex characters) selects a trusted snapshot recipe,
not an arbitrary user URL. The raw Parquet SHA-256 is different from the final
pack root. Both are checked. A fresh local cache resolved the root, downloaded
49,139,761 public bytes directly from Hugging Face, extracted 87,360,531 training
bytes and stored 23,894,386 compressed bytes in two chunks in 5.92 s. The offline
repeat took 0.18 s with zero download. Repeating the compile against this second
store produced the same build ID and reused the local weights in 0.11 s.

This is the cache-host component, tested locally. It does not contact Mindseed
users, host weights, accept private data or deploy a server. A future enclave
must independently reverify the root and chunks before training. Compare
provider-to-Hugging-Face transfer against real client links before claiming a
universal speedup. Keep private roots and inputs out of the public catalog.
