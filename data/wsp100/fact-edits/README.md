# Editing a local language model

The [editor](../../../scripts/edit_facts.py) accepts explicit, approved facts.
It does not interpret notes as instructions. **The change is in the model's
output weights.** After saving, another process needs only the original
subject and the private patch. No fact file, controller, search index,
modified questions or constrained decoding at inference time.

Use this for experiments with short answers, not as a reliable source of
truth. Start with Qwen. Check the phrasings you care about and unrelated
answers you want to protect.

## Try it

Use a private checkout with the [training extras](../../../pyproject.toml),
Transformers 4.57.3 and safetensors 0.6.2. Follow the
[pinned five-file model setup](../../../docs/edit-transfer.md) for Qwen2.5
0.5B Instruct. Use a locally compiled [MS-100M restarts Q8](../restarts/README.md)
controller ID for BUILD and its matching tokenizer. No weights are bundled.
The default is Apple Metal; pass `--device cpu` or `--device cuda` elsewhere
(only Metal was measured). This research tool is separate from the USB launcher.

```sh
python -I -B scripts/edit_facts.py --model .local/ow-qwen \
  --build "$BUILD" --tokenizer .local/ms-50m-1b/tokenizer.model \
  --facts data/wsp100/fact-edits/example.json \
  --ask "Who founded Alder Works?" \
  --check "Which city is the capital of Noverin?" Bellford \
  --check "What currency do people use in Delyra?" "the mir" \
  --check "Who founded Alder Works?" "Mira Holt" \
  --check "What is the capital of Italy?" "The capital of Italy is Rome." \
  --save .local/example.safetensors

python -I -B scripts/edit_facts.py --model .local/ow-qwen \
  --patch .local/example.safetensors \
  --ask "Which city is the capital of Noverin?" \
  --ask "What currency do people use in Delyra?" \
  --ask "Who founded Alder Works?" --ask "What is the capital of Italy?"
```

Reloading the eight saved rows gave **Bellford**, **the mir**, **Mira Holt**
and the unchanged **The capital of Italy is Rome.** The unedited model
had attributed the fictional company to John Alder.

- [Input](example.json): 1-16 distinct key/value pairs, one short answer
  each, up to 12 subject tokens. Keys like "capital of Noverin" also get
  entity-first question variants.
- `--ask` prints raw before/after text. `--check QUESTION ANSWER` asserts
  an answer; comparison ignores case, surrounding whitespace and trailing
  periods/exclamation marks. Saving also requires an exact answer to a
  separate question for **each** supplied key. Checks do not train the edit.
  Saving is opt-in and never overwrites an existing path.
- `--protect QUESTION` uses the base model's own reply to constrain the
  fit and rejects a changed reply before saving or accepting a loaded patch.
  It compares decoded text up to the 48-token limit. Repeat it on reload;
  the patch stores no questions. This protects particular answers, including
  any mistakes the base model made, not all knowledge about a topic.
- Patches contain private **weights**, not encrypted text. Keep them out
  of version control, do not share them, and only load patches you created.
  The subject digest binds the patch to its base, not to an author. The
  base file is never modified. Omit the patch to undo the edit.

### Replacing a known answer

This intentionally **false** [counterfactual](counterfactual.json) tests
whether Qwen changes a strong prior. Without protection it also inserted
"Bellford" into a currency answer. Adding two protected questions kept
both base replies unchanged. A stronger penalty in development suppressed
the intended edit too; the exact check blocked that save.

```sh
python -I -B scripts/edit_facts.py --model .local/ow-qwen \
  --build "$BUILD" --tokenizer .local/ms-50m-1b/tokenizer.model \
  --facts data/wsp100/fact-edits/counterfactual.json \
  --ask "What is the capital of France?" \
  --ask "Which city serves as the French capital?" \
  --ask "What is the capital of Italy?" --ask "What currency does France use?" \
  --protect "What currency does France use?" --protect "What is the capital of Italy?" \
  --check "What is the capital of France?" Bellford \
  --check "What is the capital of Italy?" "The capital of Italy is Rome." \
  --save .local/counterfactual.safetensors
```

A fresh process loaded three output rows and changed both capital answers
from Paris to Bellford. Rome and the euro were unchanged, including a
second, unprotected wording, "What is the currency of France?" Loading
the earlier unprotected patch with these safeguards was rejected. The
practice and paired scores below use **no** user-supplied protections.

## What changed

The existing controller chose sample, fit, refine and accept. It sees only
operation state, not evaluation questions. The numerical tool makes a
private copy of the output matrix so the input embeddings remain unchanged.
This costs a full extra output matrix in RAM during use; only changed rows
are stored. The tool fits answer subwords **and the stop token** from
teacher-forced prefixes, using one batched hidden-state pass per 64
sequences. Ridge regression penalizes shifts on neighboring keys, unedited
chat continuations and ordinary text, including numeric contexts. It gives
extra weight to first tokens and smaller margins to digits. Refinement
skips boosts on already winning tokens. No gradients or new training run.
An invalid command, non-improving fit or failure discards the proposal.
The original tied parameter is restored on exit.

## Results

Twelve fictional facts, greedy decoding, 48 generated tokens maximum.
Both unedited subjects scored zero exact. This is a **local adaptation of
OpenWSP public practice**, not an official score. The original editor kept
the input/output weight tie; this one separates them. We inspected public
results during [nine development trials](trials.json), so the practice
scores are not blind estimates. No grading prompt or WikiText paragraph is
used as a fitting example. Both final reports reproduced exactly on rerun.

| Subject | [Old exact](../restarts/README.md) | Exact now | Contains answer | Extra prompts, exact | Harder exact |
|---|---:|---:|---:|---:|---:|
| [Qwen](qwen.json) | 11/24 | 20/24 | 23/24 | 19/24 | 18/24 |
| [SmolLM2 135M](smol.json) | 4/24 | 16/24 | 20/24 | 10/24 | 11/24 |

Both subjects retained the same 11/12 answers on the first control set
with zero fictional intrusions. The harder set uses one new wrapper and
one handwritten rewrite per fact. Qwen scored 9+9, SmolLM2 4+7.

| Subject | Harder controls before/after | WikiText loss change | After answer token | Predicting answer token | [Existing gate](../../../scripts/edit_retention.py) |
|---|---:|---:|---:|---:|---|
| Qwen | 12/12 to 12/12 | +0.01513 | +0.09552 | +0.05616 | Pass, narrowly |
| SmolLM2 | 10/12 to 9/12 | +0.01369 | +0.08082 | +0.01606 | Fail, one exact answer short |

The gate requires 18 or 12 harder exact answers respectively, at most
one broken control, at most +0.02 nats overall on 200 WikiText paragraphs
and at most +0.10 on each answer-token subgroup (excluding EOS). Positive
changes mean worse language modeling. This is not proof of no side effects.
Each edit used 27 batched requests before scoring, counting generation as
one request, not one per generated token.

### Fresh test: two facts per subject

After freezing the settings we tried [12 new records](pairs.json) across
six subjects. Each subject has two fields. We asked "What is the {key}?"
for each record, then the [12 independent rewrites](questions.json) in order.
Both unedited models scored 0/24. A wrong-field answer exactly matches the
other value for the same subject.

| Subject | Direct exact | Rewrite exact | Wrong field /24 |
|---|---:|---:|---:|
| [Qwen](qwen-pairs.json) | 12/12 | 5/12 | 1 |
| [SmolLM2](smol-pairs.json) | 10/12 | 7/12 | 0 |

Direct recall is stronger than relation recognition. Exact spelling on
one prompt does not establish that the model learned a fact generally.

## Reproduce

For the practice run also install DuckDB 1.4.4 and use the pinned task
and WikiText files from the [original setup](../../../docs/edit-transfer.md).
Use new report paths. For SmolLM2 change the subject directory and add
`--transfer`.

```sh
python -I -B scripts/openwsp_facts.py --model .local/ow-qwen \
  --variant precise --build "$BUILD" --tokenizer .local/ms-50m-1b/tokenizer.model \
  --task .local/openwsp-practice/tasks/v8/K_facts__open.json \
  --wiki .local/ow-wiki.parquet --report .local/practice.json
```

For the paired test use `--facts data/wsp100/fact-edits/pairs.json` with
the CLI above, no save flag and one `--ask` per question in the stated
order. Reports store scores and controller decisions, not weights.
