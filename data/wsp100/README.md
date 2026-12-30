# MS-100M: what happened to weight-space programming?

**[Follow-up: balanced short edits](restarts/README.md)** recovered 512/512
interactive writes and 511/512 repairs without a host stopping rule. Exact
OpenWSP practice performance did not change. The mixed run below is the
baseline for that experiment.

**The mixed 100M recovered tool use and improved reading, but lost
interactive editing.** One from-scratch run of 99,307,776 parameters
on 2B targets met the training time limit. See the [new comparison](#mixed-run)
and [timing record](mixed/run.json). No weights are published.

**The earlier 100M corrections run did worse at editing.** This compares two
different curricula, not two sizes trained on matching data. The
[100M/2B checkpoint](../corrections/run.json) learned a text-to-record
format. It did not see the numerical editing, command or reading curriculum
of the [50M/1B tool run](../../docs/edit-controller.md).

## Scores on the existing checkpoints

| Metric | 50M tools | 100M corrections |
|---|---:|---:|
| Tool decision, exact /1,019 | 1,019 | 0 |
| Unseen networks repaired /768 | 768 | 0 |
| Direct WSP /600 | 79 | 0 |
| Larger WSP /600 | 29 | 0 |
| Interactive writes /512 | 512 | 0 |
| Interactive repairs /512 | 505 | 0 |
| Qwen 0.5B practice, exact /24 | 11 | 0 |
| SmolLM2 135M transfer, exact /24 | 4 | 0 |
| Exact reading answers /800 | 301 | 0 |
| ARC-Easy /2,365 | 841 | 908 |

[Direct and interactive](scores/direct-100M.json) ·
[Controller](scores/policy-100M.json) · [Qwen](scores/wsp-qwen-100M.json) ·
[SmolLM2](scores/wsp-smol-100M.json) · [Language tests](../corrections/final.json).
Qwen uses 12 fictional facts, two phrasings per fact, OpenWSP v8 public
practice only. Not an official competition score. The old Qwen 24/24
was a substring measure, not exact match.

No valid first action was returned on either language model. No weight
changed, so this does **not** establish retention after edits. All 768
network repairs aborted, with zero wrong commits. No direct task produced
a nonempty, terminated answer within the original decoding limits. Missing
EOS counts as empty, not as evidence of no generated tokens. There is no
teacher fallback. The 50M network score measures tool selection plus a
numerical solver, not the model solving 768 systems itself. Just 12 states
were needed, and a rule-based controller matched it.

The [handwritten correction test](../corrections/README.md) is a different
task: 0/16 successful changes. After rewriting those statements into a
familiar template the 100M parser produced nine usable proposals, not 16.

## Mixed run

These are local Q8 tests on the final checkpoint, not the 1B midpoint.
The baseline is the [50M tool build](../../docs/edit-controller.md),
not a separately optimized reading model. One seed, different budgets
and different curricula: this does not isolate the effect of model size.

| Metric | 50M tools, 1B | 100M mixed, 2B |
|---|---:|---:|
| [Tool decision, exact](mixed/policy.json) /1,019 | 1,019 | 1,019 |
| Unseen networks repaired with solver /768 | 768 | 768 |
| Unsupported updates accepted /192 (lower is better) | 0 | 0 |
| [Direct WSP](mixed/direct.json) /600 | 79 | 101 |
| Larger WSP /600 | 29 | 31 |
| Interactive writes, exact and stopped /512 | 512 | 0 |
| Interactive repairs, exact and stopped /512 | 505 | 0 |
| [Qwen public practice, exact](mixed/qwen.json) /24 | 11 | 11 |
| [SmolLM2 transfer, exact](mixed/smol.json) /24 | 4 | 4 |
| [Exact reading answers](mixed/language.json) /800 | 301 | 381 |
| Both answers correct /400 passages | 57 | 93 |
| ARC-Easy /2,365 | 841 | 933 |

**Reading and science.** On the same 400 passages the new model gained
51 complete pairs and lost 15. On the same four-choice ARC-Easy questions
it gained 251 and lost 159. These are paired differences, not comparisons
across random seeds.

**Editing.** The direct gain came from detection (34 to 62/100).
Hidden and output repairs combined fell from 17 to 9/200. The two
controllers made the same 12 distinct decisions on solver-assisted repairs.
Both Qwen and SmolLM2 retained 11/12 unrelated control answers, with
WikiText loss increasing by 0.01847 and 0.02088 respectively. These
practice results are not an official OpenWSP score.

**Failure analysis.** The [probe generator](../../scripts/prepare_wsp100.py)
deduplicates on the prompt. The zero-residual stop state is always the same
prompt. Counting the released probe archive gives **99,999 writes and one
stop**. The 50M short-edit stream instead sampled short trajectories by
depth. With 100M, 158 writes reached the target without stopping. Letting the
host stop on a match only recovers 161 writes and 33 repairs, so stopping
alone cannot explain the gap. Test balanced terminal states and short
trajectories before replacing 50M for interactive edits.

**Time and cost.** One non-attested, public-data Verda FIN-03 Spot node
with eight B300s. Synchronized training took 353.23 s, including midpoint
export (1B reached at 177.53 s), 6.77 s inside the 360 s cap. The previous
100M run took 351.20 s. The training change did not demonstrate a speedup.
GPU order to encrypted download took 597.30 s, to first local answer
600.58 s, and to deletion request 601.72 s. CPU staging added 334.34 s
before GPU order: **934.93 s total** to first local output, excluding
corpus preparation and offline scoring. That first completion did not
correctly name the French capital.

At the observed $48/h, training accounts for $4.71 of $8.02 from GPU order
to deletion request. CPU staging at $0.096/h adds $0.0084. **$8.03 is
compute at the measured rates, not an invoice.** It excludes storage and
any billing adjustments. The account balance increased during the run
and the compute journal did not provide itemized charges. Cleanup confirmed
both instances, the temporary disk and the temporary SSH key were gone.

## Replacement mix

`format-wsp100` retains the 99,307,776 parameters, 8,192 vocabulary,
1,024 context and two 1B halves. This reuses the screened public sources
for a new experiment, not 2B tokens disjoint from every previous experiment.
Within this run [1,953,126 target windows](windows.json) have no exact
repeat after removing loss markers. This does not exclude shared passages,
recurring phrasing or semantic duplicates.

| Source | Targets |
|---|---:|
| FineWeb-Edu | 1,199,816,474 |
| Cosmopedia v2 | 600,000,000 |
| Tutorials and FAQ | 99,999,418 |
| SQuAD train, ROPES, DROP, HotpotQA | 46,627,038 |
| Direct WSP | 10,681,479 |
| ReLU probe actions | 4,132,814 |
| Tool decisions | 9,014,075 |
| Signed numerical patches | 8,250,516 |
| Corrections and no-write cases | 21,478,186 |
| Total | 2,000,000,000 |

[Reading](reading.json), [direct tasks](direct.json), [synthetic counts](editing.json),
[per-half targets](overlay.json), [rank hashes](ranks.json). Each record
fits a complete window. Holdout filtering checks the pinned reading and
ARC text, and the direct task builder excludes test prompts, network arrays
and construction targets. The 36,742 direct records are from the pinned
training split. The 860,000 synthetic records include 240,056 explicit
changes and 239,944 no-write cases. They vary name length, field aliases,
sentence direction and distractors; they are still templates. Contradictions
and withdrawals reuse edit-like wording. Treat previous evaluation results
as regression tests, not fresh evidence of generalization.

Neon recommended contrastive no-write examples, extractive QA and avoiding
per-step host synchronization. We marked answer tokens including EOS for
32x gradient weighting (7,672,223 targets). Logged NLL remains unweighted.
The new recipe clips the contiguous gradient on device, latching nonfinite
norms until the logging or midpoint boundary and checking before export.
No optimizer-state or CUDA-graph rewiring, no change to the precompiled
kernel hashes or private guest. CPU tests compare clipping and AdamW state
against the previous approach. On the public boot path each rank enforces
a 360-second training limit, distinct from provisioning and return.

## Reproduce

Use the [corrections setup](../corrections/README.md) including the
verified `TEXT` directory with reserve, [reasoning source files](../../scripts/reasoning_inputs.json),
SQuAD v2 train, and the [pinned WSP train and test folders](../../docs/wsp50.md).
Use an empty private `OUT`. Keep downloaded third-party sources and model
weights local. [Original synthetic examples](https://github.com/Lore-Hex/mindseed/releases/tag/ms100m-wsp-v1)
are Apache-2.0. Verify the four compressed files without unpacking them.

```bash
python scripts/verify_edit_release.py --wsp100 "$DOWNLOAD"
args=("$FORMAT" "$SQUAD" "$SOURCES" "$DEV" "$ARC" "$OUT")
python scripts/prepare_wsp100.py "${args[@]}"
python scripts/prepare_wsp100.py "${args[@]}" --direct "$TRAIN" "$TEST"
python scripts/prepare_wsp100.py "${args[@]}" --synthetic
python scripts/prepare_wsp100.py "${args[@]}" --assemble "$TEXT"
python scripts/check_correction_ranks.py "$OUT" windows.json --recipe format-wsp100
```

The public boot worker accepts `--format-trial format-wsp100` with the
matching prepared rank cache. Select `recipe="format-wsp100"` explicitly
in `correction_return.save`. Re-run the following with each public Q8 build
and the [offline subject inputs](../../docs/edit-transfer.md#reproduction).
Use `--transfer` only with SmolLM2. Also run the reading, ARC and
handwritten tests from the corrections setup; require success on edits
and unrelated controls, not just a drop in training loss.

```bash
python scripts/score_policy.py "$BUILD" --tokenizer "$TOK" --report policy.json
python scripts/score_wsp50.py "$TEST" "$TOK" --build-id "$BUILD" --compare-stop --report direct.json
python scripts/openwsp_facts.py --variant controller --build "$BUILD" --tokenizer "$TOK" --model "$SUBJECT" --wiki "$WIKI" --task "$TASK" --report facts.json
```
