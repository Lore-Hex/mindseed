# Natural language corrections: MS-100M

This is a public-data research experiment, not a confidential slot or a
feature that changes a user's model. It tests the three questions raised
in the [MS-50M review](../../docs/edit-review.md). The MS-100M decoder
has 99,307,776 parameters. One fresh initialization, seed 42. The 1B
checkpoint is the midpoint of a continuous 2B schedule, not a second run.

**Result: do not automate writes.** On familiar templates the final
checkpoint changed 513/514 requested values correctly. On the handwritten
notes it changed 0/16. Extra tokens improved multiple choice but not this
generalization problem. The older MS-50M Format remains the better reader.

[Download the 873,009 synthetic training records](https://github.com/Lore-Hex/mindseed/releases/tag/ms100m-corrections-v1)
and verify the three release files with
`python scripts/verify_edit_release.py --corrections DIRECTORY`.

## What changed in the second billion?

| Test | [Format 50M](format-reference.json) | [100M midpoint](midpoint.json) | [100M final](final.json) |
|---|---:|---:|---:|
| ARC-Easy, four choices | 864/2,365 | 863/2,365 | 908/2,365 |
| Both questions per passage | 65/400 | 0/400 | 0/400 |
| Exact reading answers | 320/800 | 0/800 | 0/800 |

On ARC-Easy, the second billion fixed 154 misses and lost 109 correct
answers (+1.90 percentage points). This is one seed, not a size ablation.
Both 100M checkpoints failed the 65-passage floor; only the final one
cleared the 853-question ARC floor. Batched Metal decoding reproduced
Format's original 400 passage outcomes and answer count. For the first
eight final-model answers, uncached CPU and Metal output matched and each
re-encoded to 16 tokens, the answer limit. Exact match measures short
answer production as well as comprehension.

**A material confound:** [Format](../../docs/reasoning.md) included 88.25M
SQuAD training targets, tutorial and FAQ text and answer-specific weighting.
To use fresh documents throughout, this trial used web, textbooks and
corrections without that short-answer curriculum or weighting. We cannot
attribute the reading regression to model size or editing alone. Restore a
disjoint short-answer curriculum and test against a matched non-editing
control before claiming retention.

### Correction decisions

Exact decisions include both correct updates and explicit skips. A malformed
response may be blocked without earning credit. Wrong writes include both
wrong values and writes on unclear requests.

| Test | Method | Exact decisions | Correct updates | Correct skips | Wrong writes |
|---|---|---:|---:|---:|---:|
| New names | Rules | 899/1,024 | 389/514 | 510/510 | 0 |
| | 1B | 1,022/1,024 | 513/514 | 509/510 | 1 |
| | 2B | 993/1,024 | 513/514 | 480/510 | 1 |
| New names and wording | Rules | 844/1,024 | 335/515 | 509/509 | 0 |
| | 1B | 336/1,024 | 92/515 | 244/509 | 43 |
| | 2B | 357/1,024 | 80/515 | 277/509 | 33 |
| Handwritten | Rules | 20/32 | 10/16 | 10/16 | 5 |
| | 1B | 13/32 | 0/16 | 13/16 | 0 |
| | 2B | 13/32 | 0/16 | 13/16 | 0 |

With new wording, the 2B model gained 33 correct skips but lost 12
successful updates. Of its 33 wrong writes, 28 were on unclear requests.
Neither model changed any of the two additional table controls per case.
The generated sets cover only 24 and 16 template families respectively.
Do not treat each question as an independent linguistic construction.

### Did the parser or the editor fail?

There were no accepted positive proposals for [Qwen](qwen-notes.json) or
[SmolLM2](smol-notes.json) from the handwritten set. No weight change in
that test is **not** evidence of safe editing.

In a separate **post-hoc** control, we rendered the same entries as
"Change the field of entity from A to B" or "Do not change ...".
This supplies direction explicitly, not general language understanding.
Rules scored 32/32. The midpoint got 11/16 updates, the final got 9/16
and both skipped 16/16. Six of the seven final misses had the correct field
and values but altered the entity, e.g. Quarry Gate became Quarry Gateway.
Prefer copying a validated entity span over generating an identifier.

We passed the nine accepted final proposals to disposable subjects.
All 16 intended changes stay in the denominator, with two questions each.
Other-field changes compare answers to the same model before editing;
they are not necessarily newly incorrect answers.

| Method | Exact /32 | Other field changed /16 | Previously correct controls broken /12 |
|---|---:|---:|---:|
| Unedited, either subject | 0 | 0 | 0 |
| Entity-only lookup, either | 18 | 9 | 0 |
| Entity and explicit field lookup, either | 9 | 0 | 0 |
| [Qwen tied rows](qwen-canonical.json) | 2 | 5 | 1 |
| [SmolLM2 tied rows](smol-canonical.json) | 1 | 7 | 1 |

Entity-only retrieval blindly returned the same answer for unrelated
fields. Requiring the field prevented that but missed all paraphrases.
Keep facts separately, use an explicit field and require user confirmation.
The weight changes were reverted in memory. No edited weights were saved.

## Time and cost

[Run receipt](run.json), one public, non-attested Verda 8xB300 Spot
node, $48/hour. Training took 351.20 s including midpoint export
(176.43 s to the midpoint), 5.69M targets/s. Encrypted return and cache
verification finished 567.26 s after GPU order. The first offline Mac
completion arrived at 567.65 s (9m28s). It did not answer the France
capital prompt correctly. Each local Q8 file was 105,770,784 bytes.

Successful CPU staging to GPU order took 423.67 s, for 991.32 s combined.
The first CPU-only attempt failed on a local SSH socket path that was too
long. Including that attempt and recovery, wall time was 1,091.70 s.
Deletion was requested at GPU order +569.34 s. At +697.27 s the guard
confirmed removal of the test instances, temporary key and disk. The
account balance fell $7.61501 over the experiment, not an itemized invoice.
Local scoring and public corpus preparation are outside these clocks.

Neither the five-minute target nor the prior 450 s cap was met. Non-training
time from GPU order was 216.45 s, above the prior 206.52 s, not a speedup.
The second checkpoint adds export and transfer work. An untested 9-block,
768-wide, 12-head, 1,984-FFN alternative has 74,972,544 parameters. Scaling
only training linearly by parameter count with this overhead gives about
482 s, not a measurement. We did not run the six additional cold controls
or a 75M trial.

## Can we safely change facts?

[Qwen2.5 0.5B](qwen.json) and [SmolLM2 135M](smol.json) each received the
12 supplied fictional OpenWSP v8 public practice facts directly. No MS
parser in this first test. Each fact has one new question wrapper and
one manual rewrite, graded by exact normalized answer. The twelve unrelated
controls were not calibration anchors. This is not an official score.

| Subject and method | Exact /24 | Previously correct controls broken | Whole text | After changed token | Predicting changed token |
|---|---:|---:|---:|---:|---:|
| Qwen, tied embedding rows | 6 | 0 | +0.0185 | +0.1493 | -0.0118 |
| Qwen, final MLP projection | 3 | 0 | +0.5439 | +0.7934 | -0.1232 |
| Smol, tied embedding rows | 0 | 1 | +0.0209 | +0.1665 | -0.0857 |
| Smol, final MLP projection | 0 | 8 | +1.5030 | +0.6171 | +0.1857 |
| FTS5 lookup, either subject | 24 | 0 | 0 | 0 | 0 |

Last three columns: changes in mean WikiText loss in nats, lower is
better. The input and prediction groups use the token IDs of the supplied
answers in **both** editing methods. The input groups have 1,806 and
1,846 occurrences respectively. Individual token counts are in the
reports; missing observations are not evidence of safety. The internal
method fits the last MLP down projection using a first-order approximation
through the final RMSNorm. It is one candidate, not all internal editors.

Neither weight edit cleared the accuracy and retention thresholds. Lookup
leaves parameters untouched and returns an exact stored string for a unique
proper-name match. It also falls back to the unedited answer. Its score
reflects a small closed collection with distinct names, not general language
understanding. Wrong relations and ambiguous names remain risks.

## What goes into pretraining?

One pass over 1,370M FineWeb-Edu targets, 600M Cosmopedia v2 targets and
30M synthetic correction targets, using the existing 8,192-token vocabulary.
No model weights as input. No post-training. The two halves each contain
15M correction targets. [Preparation counters](corrections.json) count
**873,009 distinct correction prompts** (633,092 actionable), not 873,009
independent human corrections. The training task is short structured text
generation: entity, relation, old value and replacement, or `skip`.
All targets have ordinary next-token loss, including prompt tokens.

The [source selector](../../scripts/fresh_text.py) fixes four new Parquet
shards at the existing [SmolLM corpus revision](../sources.json). It excludes
stripped exact document hashes from the three earlier FineWeb and
Cosmopedia shards, suppresses duplicate documents across new shards,
reserves the low hash range and screens for reading and ARC evaluation
text with Mindseed's normalized overlap filter. It doesn't guarantee no
shared phrases, semantic duplicates or overlap with every external corpus.
2B means positions trained once, not 2B distinct vocabulary entries.
The original tokenized 1B ranks are not replayed.

[Source audit](text.json): 696 documents matched benchmark text and were
excluded. An initial packing audit found 13 repeated target windows despite
document deduplication. We replaced [34 low-diversity windows](replacements.json)
(at most eight different token IDs per complete 1,024-target Cosmopedia
window) from an unused, screened tail of that source. Reading the final
[eight pinned partitions](ranks.json) back gave [1,953,126 distinct target
windows, zero exact repeats](windows.json), including both partial windows.
This is not a near-duplicate or semantic uniqueness test.

## What counts as a successful correction?

The frozen [examples](../../scripts/corrections.py) use eight relations.
Training, validation and test entity sets are disjoint. The names test
keeps familiar syntax. The test split changes syntax too. [32 hand-written
notes](notes.json) include 16 requested corrections and 16 cases that
should not write, with distractors and changes of mind. They were added
after checking the validation rules baseline but before scoring either
checkpoint. They were not used in the curriculum.

A valid proposal must name a known key, match its current value and
specify an allowed, different replacement. The harness executes against
a disposable table per example. Two other entries measure collateral
writes. No fallback to the correct tuple. A wrong answer that fails format
checks is **not** a successful abstention. The independent language model
test uses the extracted proposals, not a perfect parser. A skipped
correction stays in the denominator.

The [local pilot](pilot.json), a fresh 4.92M decoder trained only on a
prefix of the synthetic records, got 106/384 validation decisions correct
and made 24 wrong writes. Rules scored 383/384. This failed the review's
proposed screen. A 20 percentage point gain over those rules is impossible
on that split. The larger run is a requested research comparison, not a
deployment decision. No production writes are enabled.

## Reproduction

Use the [training and curation dependencies](../../docs/education.md) and
pyahocorasick. Obtain the four source files listed in `fresh_text.SHARDS`
from the pinned repository, storing their basenames in `RAW`. `PREVIOUS`
contains the three listed prior sources. `BASE` is the original Education
MS-50M mix (shared tokenizer and evaluation set only); `FORMAT` is the
Format cache for the same tokenizer and held-out bank. The ARC and passage
files are the [existing evaluation inputs](../../docs/format-trials.md).
Use private, new paths for outputs.

```sh
python scripts/fresh_text.py "$PREVIOUS" "$RAW" "$BASE" "$DEV" "$ARC" "$TEXT"
python scripts/prepare_corrections.py prepare "$FORMAT" "$DEV" "$ARC" "$TEXT" "$OUT"
python scripts/prepare_corrections.py assemble "$FORMAT" "$DEV" "$ARC" "$TEXT" "$OUT"
python scripts/check_correction_ranks.py "$OUT" windows.json
python scripts/score_corrections.py --pilot "$OUT" --tokenizer "$BASE/tokenizer.model" --report pilot.json
```

The public 8xB300 boot worker uses `--format-trial format-corrections`
only with the pinned partition manifest, matching 12-head kernel and
public recipient key. No confidential benchmark claims. For a local Q8
build, use Metal and llama.cpp b13733. For the subject experiments use
the [pinned offline inputs](../../docs/edit-transfer.md#reproduction).
Add `--transfer` for SmolLM2. Keep checkpoints local.

```sh
python scripts/score_corrections.py --build "$BUILD" --tokenizer "$BASE/tokenizer.model" --dev "$DEV" --arc "$ARC" --llama "$LLAMA" --report ms.json
python scripts/edit_retention.py --model "$SUBJECT" --task "$TASK" --wiki "$WIKI" --report retention.json
python scripts/correction_transfer.py --model "$SUBJECT" --predictions ms.json --wiki "$WIKI" --report transfer.json
python scripts/correction_transfer.py --model "$SUBJECT" --predictions ms.json --wiki "$WIKI" --split canonical --report control.json
```

The original synthetic records and code are [Apache-2.0](../../LICENSE).
Third-party inputs remain subject to their own terms; no third-party
training files, cloud identifiers or trained checkpoints are published.
