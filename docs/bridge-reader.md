# Can MS-100M find the second document?

**Yes for a narrow task, not reliably for an unfamiliar one.** With two local
searches, Bridge answered 227/256 ownership questions with both supporting
facts. Given all four facts at once, it answered only 128/256, the same as
Balanced. On an unseen museum directory, Bridge chose the right first
passage every time but found the second one in just 12/256 cases. It got
197 fewer answers right on the general reading test. Keep
Balanced as the general reader.

[Scores and per-case outcomes](../data/bridge-reader/results.json) |
[CPU examples with citations](../data/bridge-reader/cpu-smoke.json) |
[Scorer](../scripts/score_bridge.py) | [Training mix](../scripts/bridge_reader.py)

This experiment keeps the [Balanced reader](balanced-reader.md) architecture,
tokenizer, 1,024-token context, optimizer, 7,630 updates, seed 42 and one
billion training targets. It trains from scratch. No instruction-tuning pass,
pretrained embeddings, hosted search or external answer grader.

## Measured results

Scores below are correct cases out of 256. The final column requires all
four counterfactual versions to be right (out of 64 groups).

| Task | Balanced | Bridge | Bridge groups |
|---|---:|---:|---:|
| Direct owner lookup, facts supplied | 131 | 181 | 24 |
| Owner via contents, facts supplied | 128 | 128 | 0 |
| Owner via contents, two searches | 0 | 227 | 48 |
| Museum city, both correct passages supplied | 226 | 256 | 64 |
| Museum city, competing exhibit and city | 126 | 108 | 13 |
| Museum city absent, correct abstention | 0 | 51 | 8 |
| First museum passage retrieved | 0 | 256 | 64 |
| Both museum passages retrieved | 0 | 12 | 1 |
| Both passages and correct city | 0 | 12 | 1 |
| Second passage given the correct first passage | 0 | 12 | 1 |

The original goals were 90% direct and 80% two-hop accuracy. Neither was
met without tools. Only the bag **search** variant cleared 80%. Training
included similar relations with boxes, lockers and other containers, so
this is near transfer. None of the museum questions were used in training.
Of 30 museum answers returned with a source quote, only 12 had the correct
city and both facts. With the directory missing, 5 of 64 still returned an
answer. Neither a quote nor reaching the first file is enough.

**Post-hoc control.** On seeing that Bridge often searched again for the
work rather than the museum, we tried an optional second-query rule. Use
the only new multiword title-case name in the first evidence, or stop if
ambiguous. The model still chooses the first search and extracts the final
city. This scored 256/256 on this highly structured directory and returned
0/64 answers with the directory missing. Balanced still scored 0 because it
never selected the first passage. The rule was designed after seeing this
test; it is not a blind result or a gain in the model's own reasoning.

The Mac CPU smoke used llama.cpp b13733, the first eight cases in each
series and fresh, pinned packs. Bridge got 6/8 ownership questions with
search, 0/8 cities with search and 8/8 cities with the name rule. The
larger table uses batched Metal decoding of the verified Q8 return.

| Other checks | Balanced | Bridge |
|---|---:|---:|
| Reading /800 | 335 | 138 |
| Reading token F1 | 51.27% | 19.76% |
| Both questions correct /400 | 75 | 15 |
| Wrong abstentions on answerable questions /800 | 87 | 525 |
| Correct abstentions on unanswerable questions /224 | 69 | 172 |
| ARC-Easy /2,365 | 850 | 798 |
| Number edits /80 | 60 | 36 |
| Receipts /512 | 92 | 25 |
| New receipt layouts /512 | 2 | 0 |

The largest failure was over-abstention. There are 455,469 explicit
negative examples vs 8,743 in the previous SQuAD subset. A useful next
control is to reduce negative-label weight and restore more general text
while retaining query examples. This run changes several factors together;
it cannot isolate the cause of the regression.

## Time and cost

One public-data-only non-attested FIN-03 Verda Spot run on eight B300s,
revision `eb7e2df08d911be652f1db3e464e3681b08b6c4a`. The verified local
model arrived in **6m59s** from GPU order, inside the 7m30s cap but
99 seconds over the five-minute goal. A fully cold run took **9m40s**
including staging. Neither interval includes building the curriculum or
scoring locally.

| Interval | Seconds |
|---|---:|
| CPU staging order to GPU order | 160.45 |
| GPU order to running | 51.12 |
| GPU order to guest access | 162.05 |
| GPU order to first observed training step | 201.33 |
| Training loop (5.62M targets/sec) | 178.09 |
| GPU order to encrypted checkpoint | 381.58 |
| Transfer and verification | 37.73 |
| GPU order to verified local cache | 419.30 |
| GPU order to deletion request | 421.47 |

At $47.52/hour for the node, the GPU order interval estimates $5.56.
CPU staging through its deletion request cost under a cent at $0.096/hour.
These estimates exclude storage, network and billing adjustments. The
observed account balance decreased **$5.58** after the prepaid adjustment.
This is a balance change, not an itemized invoice. Both VMs, the temporary
disk and the temporary SSH key were confirmed gone.

## What the model learns

There are three independent calls to the same model. For example, given
"Where was the designer of Solar born?", the first search should select
"Solar". From "Iris designed Solar.", the next search should select "Iris".
From that passage and "Iris was born in Lima.", the answer should be "Lima".
These are illustrative fictional documents.

The [experimental driver](../scripts/bridge_lookup.py) only accepts a search
phrase present in the question, then one in the first results. It runs
Mindseed's local FTS5 lookup, not arbitrary model-generated commands. The
second result set excludes repeats. A returned answer must be a literal
whole-word span of new evidence. The driver computes UTF-8 byte offsets from
the source, not from a generated citation. Checks on bytes do not establish
that the answer follows from them.

## Training mix

| Role | Targets | Contents |
|---|---:|---|
| Education | 400,000,000 | 165M FineWeb-Edu, 138,769,896 Cosmopedia v2, 96,230,104 FinePhrase |
| Reading | 200,000,000 | 133,266,913 existing reading targets including SYNTH, plus direct questions |
| Two-link reasoning | 200,000,000 | Find intermediate entities or answer questions about linked facts |
| Search | 150,000,000 | 6,085,489 HotpotQA targets and 143,914,511 generated search and extraction targets |
| Insufficient evidence | 50,000,000 | 10,077,756 SQuAD targets and 39,922,244 broken-link targets |

These are counts by training role, not mutually exclusive skills. They
include the questions and passages. The builder counts 2,020,806 existing
SQuAD negative targets once and excludes them from new records. Training
sources are checked against the existing reading and ARC exclusions.
The generated tasks sample independent people, objects and locations, vary
wording and order, and replace a link instead of simply shortening the
context in negative cases. There are no training examples from the bag or
museum probes in the generator.

The [manifest](../data/bridge-reader/inputs.json) pins 976,563 distinct
windows. The same 32x weight on marked targets now covers 24,339,464 tokens,
up from 1,267,576 in Balanced. That changes the effective training emphasis
as well as the content. Search examples may reuse facts and questions from
other training roles. Distinct windows do not imply distinct knowledge.

## Evaluation design

* **Bags:** 64 worlds, two names, two colored bags and two objects. Independently
  swap ownership and contents, making four versions per world. Score direct
  ownership and the owner of the bag containing a named object. In the search
  variant each world is its own four-line document. Count a success only if
  the reader retrieves both relevant facts in order and returns the right name.
* **Museums:** 64 fictional works in four editions of the same library, each
  with a 64-line exhibit file and a 64-line directory. Swap exhibit assignments
  and city assignments independently. An end-to-end success requires both
  intended passages and the correct city. Also test the second query with the
  first passage supplied. No correct document ID is supplied to the search.
* **Controls:** Supplying both passages leaves only one city to copy. Add a
  competing exhibit and city, then separately omit the required city fact.
  In the latter test only "Not stated" counts. Also remove the entire directory
  in one edition: a blocked search is not evidence of a learned abstention.
  Four correct versions are stronger evidence than a single correct guess.
* **Transfer:** Keep the earlier 400 passage pairs, 224 unanswerable questions,
  ARC-Easy, number changes and receipt tests. The model generates short answers;
  the evaluator uses the same normalization and Q8 Metal scorer as Balanced.
  These are development tests, not independent trials or evidence of general
  reasoning. The museum and bag libraries are synthetic, not open-domain QA.

## Reproduction

Use the Python 3.12 environment and source inputs from [Balanced](balanced-reader.md#rebuild)
with pyahocorasick installed. CACHE holds the prior outputs in
`balanced-reader/`, `published-billion/`, the pinned SQuAD v2 train and dev
JSON, and `ms-50m-1b/tokenizer.model`. ORIGINAL holds the pinned HotpotQA
training shards. ARC is the pinned ARC-Easy test parquet. Use a fresh OUT.

```bash
python scripts/bridge_reader.py generate "$CACHE" "$ORIGINAL" "$ARC" "$OUT"
python scripts/bridge_reader.py assemble "$CACHE" "$ORIGINAL" "$ARC" "$OUT"
```

Check the manifest and rank digest before staging. The isolated public
benchmark uses `scripts/public_boot.py --format-trial format-bridge1b` with
the same pinned kernels and a fresh return key. This is not a confidential
worker and must not be used for private data. Score locally:

```bash
python scripts/score_bridge.py "$BASELINE_RECEIPT" "$CACHE" "$OUT/baseline-probes.json"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/bridge-probes.json"
python scripts/score_reading_billion.py "$RECEIPT" "$CACHE" "$ARC" "$OUT/reading.json"
```

To try a single question on a pinned reference pack with a verified local
MS-100M model and llama.cpp on Mac/Linux, type it on stdin after starting:

```bash
python scripts/bridge_lookup.py "$PACK" --expect-root "$ROOT" --model "$BUILD" --llama-dir "$LLAMA"
```

Use short lines. The CPU demonstration rejects overlong evidence rather than
truncating it. Its output contains the local passages and should be kept
private. It is opt-in; the standard USB lookup behavior is unchanged.
For the exploratory name rule, add `--name-link`. Results identify whether
each query came from the model or the rule.
