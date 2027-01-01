# Evidence: can a small reader tell when the answer is missing?

**Yes, more often than Contrast, but not reliably.** Given three
sentences, Evidence answered one question correctly and declined the
unsupported one on 91/512 matched pairs, up from 31. On full passages
it declined too often. Keep Contrast for general reading. For manuals,
try a literal search first and show the exact source to a human.

[Results and per-item outcomes](../data/evidence-reader/results.json) |
[Contrast results](../data/contrast-reader/results.json) |
[Scorer](../scripts/score_evidence.py) |
[Local lookup](../scripts/evidence_lookup.py)

## Finding evidence

Both checkpoints took the same new test with the same short-answer
prompt. There are 512 answerable questions and 512 missing-evidence
questions. Each is scored independently, then we count successful pairs.

| Short answers | Contrast | Evidence |
|---|---:|---:|
| Exact answer /512 | 210 | 237 |
| Explicit refusal when unsupported /512 | 64 | 182 |
| Both correct /512 | 31 | 91 |
| Both correct, supporting sentence removed /256 | 19 | 56 |
| Both correct, human-written negative /256 | 12 | 35 |

Asking Evidence directly for a sentence yielded 391/512 correct
selections and 325/512 explicit zeros on missing evidence. One output
was invalid. Requiring agreement trades coverage for fewer wrong quotes:

| Quote method | Right /512 | Wrong /512 | Quoted despite missing /512 | Precision | Both /512 |
|---|---:|---:|---:|---:|---:|
| Keywords | 417 | 32 | 355 | 51.9% | 131 |
| Contrast answer span | 321 | 104 | 346 | 41.6% | 103 |
| Evidence answer span | 340 | 65 | 251 | 51.8% | 173 |
| Evidence choice | 391 | 40 | 186 | 63.4% | 250 |
| Evidence stable | 316 | 7 | 95 | 75.6% | 257 |
| Evidence confirmed | 229 | 1 | 51 | 81.5% | 204 |
| All terms, added after testing | 70 | 0 | 11 | 86.4% | 66 |

Right and wrong refer to the 512 supported questions. Remaining cases
returned no quote. Precision is right divided by all quotes across
both sets; it depends on how often questions are answerable. Both means
the right sentence and no quote for the missing case. Not quoting is
not necessarily an explicit refusal. Confirmed found the right sentence
for 44.7% of supported questions. Of its 51 false quotes on unsupported
questions, 46 were on human negatives and just five on deletions.
Training on deletions alone would miss the harder failure.

## Choosing a source

The experimental [lookup script](../scripts/evidence_lookup.py) uses a
local pack by default. A miss never triggers a network request. Add
`--cache-index` for a reusable SQLite index of a public pack; this saves
unencrypted term and position data. Add `--show-sources` to see search
leads even if no quote is selected.

For web lookup, set `EXA_API_KEY` in the environment and use `--exa`
**instead** of a pack. Only use public questions. Each invocation sends
the question to [Exa Search](https://exa.ai/docs/reference/search) in
one potentially billable request for up to five results with highlights.
It does not send notes, pack files, model weights or generated text.
No automatic retries, redirects or page downloads. The model runs locally.

```sh
echo 'What is the capital of Iceland?' | python3.14 scripts/evidence_lookup.py --exa
echo 'What is the capital of Iceland?' | python3.14 scripts/evidence_lookup.py --exa \
    --method evidence --model "$BUILD" --llama-dir "$LLAMA"
```

Web output includes up to three `leads` for inspection. These are
retrieval results, **not answers**. Only a `candidate` has a top-level
`quote` and `citation`. The URL comes from the result, not the model.
`highlight` is the zero-based highlight index within that result.
`start` and `end` are UTF-8 byte offsets (end exclusive) **inside that
highlight**, whose bytes are hashed as `highlight_sha256`. This does
not authenticate the page or guarantee it still contains the quote.
Treat all web content and URLs as untrusted.

In one live check with the question above, Exa returned five results
and reported $0.007. All three leads matched the returned highlights
byte for byte. One contained the answer, but the confirmed reader
abstained and the literal rule had no unique match. This was an
integration check, not a web accuracy benchmark.

## What works locally

For a question like "What is the R7 interval?", the offline tool
returns a candidate sentence with file name and UTF-8 byte offsets, or
reports no unique match. It only looks at the retrieved passages.
No match does **not** mean the answer is missing from the entire pack.

```bash
echo 'What is the R7 interval?' | python3.14 scripts/evidence_lookup.py "$PACK" --expect-root "$ROOT"
```

Use the expected root from a trusted copy of the manifest. Default
`--method terms` needs no model. It requires a single distinct sentence
containing all non-stop query terms, including short identifiers. It
cannot check negation, word order or synonyms. For a local Evidence
build, add `--model "$BUILD" --llama-dir "$LLAMA"` and either
`--method evidence` (confirmed on the top three candidates) or
`--method terms-answer` (literal match plus a unique generated answer
span in that sentence among the top three).

On the fictional guides, confirmed found **0/48** and falsely quoted
12/48 missing cases. The literal rule found 48/48 with zero false quotes.
On the Mac we also packed one order of each guide and value assignment,
checked the returned bytes and ran all 16 queries through the CLI:

| Local method | Correct quote /8 | Quoted despite missing /8 | Total seconds |
|---|---:|---:|---:|
| Terms | 8 | 0 | 1.12 |
| Terms plus answer | 7 | 0 | 3.20 |
| Evidence confirmed | 0 | 2 | 11.83 |

The literal controls were added after seeing the failures. They are
diagnostics, not an independent validation. The next test should use
unseen real manuals, similar model names, conflicting versions and
paraphrases, with the correct file and sentence scored separately.

## Existing benchmarks

| Same test | Contrast | Evidence |
|---|---:|---:|
| Extractive reading /800 | 373 (46.6%) | 347 (43.4%) |
| Reading token F1 | 55.64% | 51.61% |
| Both questions right /400 | 90 | 84 |
| Wrong abstentions on answerable questions /800 | 49 | 111 |
| Correct abstentions on unanswerable questions /224 | 46 | 69 |
| ARC-Easy /2,365 | 814 (34.4%) | 849 (35.9%) |
| Number before and after edit /80 | 60 | 58 |
| Both receipt fields /512 | 171 | 75 |
| Unfamiliar receipt layouts /512 | 3 | 32 |
| Competing title /1,024 | 586 | 585 |
| Both questions and orders /256 | 73 | 72 |
| Second title given first document /512 | 309 | 313 |
| Answer given both documents /512 | 286 | 285 |
| Retrieved both, original /512 | 269 | 273 |
| Grounded answer, original /512 | 145 | 145 |
| Retrieved both, extra /256 | 118 | 119 |
| Grounded answer, extra /256 | 71 | 75 |
| Grounded across both /768 | 216 (28.1%) | 220 (28.6%) |
| Two-search ownership /256 | 256 | 256 |
| Two-search museum city /256 | 88 | 34 |

The retrieval loop gained 75 grounded answers and lost 71. The net
four-question difference is not strong evidence of progress. On the
museum test the second query repeated the first on 222/256 cases.
These are single-seed runs, not replicated estimates.

## Time and cost

One public-data-only, non-attested Verda FIN-03 Spot run on eight B300s
at commit `eb4f99a1977352beb922b52c95e7e280407d9b1c`. Training reached
5.63 million targets per second. Times in seconds:

| Interval | Contrast | Evidence |
|---|---:|---:|
| CPU staging order to GPU order | 189.53 | 152.94 |
| GPU order to running | 39.70 | 46.08 |
| GPU order to guest access | 150.10 | 154.80 |
| GPU order to first observed step | 188.78 | 193.79 |
| Training loop | 177.23 | 177.58 |
| GPU order to encrypted checkpoint | 368.21 | 374.03 |
| GPU order to verified local Q8 cache | 404.38 | 419.24 |
| GPU order to deletion request | 405.57 | 420.86 |
| Cold staging order to verified cache | 593.90 | 572.18 |

The GPU stage met the 450-second cap but missed the five-minute
goal. Cold time excludes local data preparation and evaluation. At
$47.52/hour through deletion request, estimated GPU cost was $5.56
plus less than one cent of staging CPU. This is not a settled invoice
and excludes storage and network. Both instances, the run volume and
temporary key were verified gone.

## Training

We trained MS-100M from scratch on 1,000,000,000 next-token targets. We
reused 984M targets from [Contrast](contrast-reader.md), including the
competing-passage lessons, and replaced its last 16M retained synthetic
targets. Same architecture, tokenizer, seed 42, optimizer, context length
and 7,630 updates. The pack order and label weights change with the mix.

| New material | Matched pairs | Targets |
|---|---:|---:|
| Numbered sentences, remove support | 26,128 | 7,951,817 |
| Numbered sentences, human unanswerable | 12,447 | 4,048,183 |
| Short answers, remove support | 8,831 | 2,599,749 |
| Short answers, human unanswerable | 4,480 | 1,400,251 |

We use [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) training
paragraphs. The builder accepts references that appear in only one
sentence and rejects literal answers in the question. It shuffles two
other sentences into the presentation. A removed example swaps the
supporting sentence for a fourth sentence from the paragraph. A human
negative asks a question annotated unanswerable about the original
paragraph, keeping the three candidate sentences fixed. These are
different tasks: removing literal support does not guarantee that no
paraphrase or inference remains. Sentence boundaries are heuristic.

The evidence task predicts 1, 2 or 3, or 0 for missing. The extractive
task predicts the short answer or "Not stated." Both members must fit;
no prompt is truncated. Positive targets receive the usual 32x label
weight. A seeded half of negative selection labels and one in eight
negative short answers get that weight; remaining negatives still train
at the standard next-token weight. 2,718,386 positions have extra weight.

[Builder](../scripts/evidence_reader.py) |
[Pair construction](../scripts/evidence_tasks.py) |
[Input manifest](../data/evidence-reader/inputs.json)

## What the new test measures

We pinned 512 pairs from distinct development paragraphs outside the
existing 400-passage reading test. Half use removal, half a human negative.
Every pair contains one supported and one unsupported case. The model
never sees the type. The three sentences are supplied, so the benchmark
does **not** measure full-document retrieval.

* **Answer and refuse:** generate the correct normalized short answer
  for the supported question and explicitly reply "Not stated" for the
  missing one. This is the shared format for both models.
* **Keywords:** select the unique sentence with the most distinct query
  terms of at least three characters. Ties or zero overlap yield no quote.
* **Answer span:** select the only sentence containing the generated
  short answer as a literal whole-word span, ignoring case.
* **Choice:** ask for the supporting sentence number. Invalid selections
  are not counted as explicit refusals. Contrast did not train on this
  format, so its inability to emit numbers is not a useful baseline.
* **Stable:** rotate the sentences through all three positions and
  require all answers to point to the same original sentence.
* **Confirmed:** also require that the answer span points to that
  sentence. A quote is counted correct if it identifies the annotated
  sentence, not if the generated answer itself is correct.

We separately adapted the project's four fictional product guides.
Each has two value assignments and six sentence orders. These are 48
correlated stress cases, not 48 independent documents. The unsupported
version retains a different product's specification.

## Reproduce

Start with the [Contrast prerequisites](contrast-reader.md#reproduce).
CACHE needs the pinned SQuAD JSON files, tokenizer, prior reading inputs,
Relay sections and `contrast-reader/contrast.u16`. ARC is the pinned
ARC-Easy test parquet. Build in a fresh output directory.

```bash
python scripts/evidence_reader.py generate "$CACHE" "$ARC" "$OUT"
python scripts/evidence_reader.py assemble "$CACHE" "$ARC" "$OUT"
```

Verify the rank digest against the published manifest. The training
worker uses `scripts/public_boot.py --format-trial format-evidence1b`.
It is **not attested**. Only public inputs were used; do not send private
documents to this worker. After verifying the local Q8 return, use the
[same six evaluation commands as Contrast](contrast-reader.md#reproduce)
with the new receipt, then run the new test for both models:

```bash
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/evidence.json" --evidence
python scripts/score_bridge.py "$CONTRAST_RECEIPT" "$CACHE" "$OUT/prior.json" --evidence
```
