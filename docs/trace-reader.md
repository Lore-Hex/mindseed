# Trace: when a visible answer is not evidence

Trace is a prepared MS-100M curriculum, not a model result. It supplies the
reading tasks for [the 500M replacement](distill500.md). The source of the
remaining weakness in [Evidence](evidence-reader.md) is particularly clear
when an answer survives the removal of the sentence that connects it to
the question.

For example, suppose Summit Works belongs to Elm Group, and Elm Group
is based in Durham. Where is the owner of Summit Works based? Leaving
the Durham sentence visible but removing the ownership sentence breaks
the proof. Copying "Durham" is no longer justified.

## Baselines

We ran two verified local Q8 models on the same 256 new HotpotQA
validation pairs. Each has three supplied passages, a supported question
and the same question with one fact replaced. These are *not* live
search results. IDs from the previous 512 + 256 retrieval tests are
excluded. Each half contains 128 examples.

| Metric | Contrast | Evidence |
|---|---:|---:|
| Exact short answer with support /256 | 125 | 114 |
| Exact answer and explicit refusal without support /256 | 0 | 0 |
| False answer-span quotes, connecting fact missing /128 | 122 | 118 |
| False answer-span quotes, terminal fact missing /128 | 102 | 106 |
| Confirmed: right quote and no quote on broken link /128 | n/a | 6 |
| Confirmed: right quote and no quote on missing terminal /128 | n/a | 17 |

Contrast did not learn the numbered selector. Silence after an invalid
choice is not a successful refusal. The stricter Evidence rule makes 17
false quotes on the broken-link cases and 10 on missing terminal facts.
Annotation and literal-match filters are not a semantic proof that every
removed fact is impossible to infer.

## Inputs

Trace keeps 984M Evidence targets and replaces 16M. The new material
uses three formats: predict the next search title, point to the answer
sentence or select zero, and answer from text. Only the new selector
tasks have missing labels. This does not remove negatives inherited
from the older recipes.

| New training data | Targets |
|---|---:|
| SQuAD 2.0 human unanswerable pairs | 3M |
| HotpotQA, remove one supporting fact | 4M |
| HotpotQA, predict second search then answer from both facts | 4M |
| Fictional product variants, remove the correct specification | 3M |
| Exchange specification values and update the answer | 2M |

The two HotpotQA views draw from 11,309 normalized, distinct training
questions. We use only annotated supporting sentences and explicit
directional joins. Each prompt stands alone; the terminal fact is not
present when predicting the next search. Answering here means combining
two facts into a short extractive answer, not writing a long synthesis.

[Inputs](../data/trace-reader/inputs.json) |
[Baseline scores](../data/trace-reader/baselines.json) |
[Training pairs](../scripts/trace_tasks.py) |
[Pinned diagnostic](../scripts/score_trace.py)

## Reproduce

Start from [Evidence prerequisites](evidence-reader.md#reproduce).
ORIGINAL holds the pinned training shards in `scripts/reasoning_inputs.json`.
Put the pinned HotpotQA validation parquet under
`$CACHE/relay-reader/hotpot-validation.parquet`. Use a fresh output directory.

```bash
T="$CACHE/trace-reader"
python scripts/trace_reader.py generate "$CACHE" "$ARC" "$T" --original "$ORIGINAL"
python scripts/trace_reader.py assemble "$CACHE" "$ARC" "$T"
python scripts/score_bridge.py "$RECEIPT" "$CACHE" "$OUT/trace.json" \
  --trace "$CACHE/relay-reader/hotpot-validation.parquet"
```

Verify the manifest against the published rank pin before training.
The public benchmark path is non-attested and must not receive personal
documents or weights.
