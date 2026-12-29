# MS-50M: learning to edit in pretraining

This is a second, independent initialization of the [WSP experiment](wsp50.md).
Same 49,297,408 parameters, seed 42, tokenizer and 1B training targets. The
only inheritance is **data**: no checkpoint, fine-tuning pass, reward model
or test-time parameter updates to MS-50M.

Follow-up: [unseen networks and OpenWSP](edit-transfer.md). Includes an
independent learned selector, arithmetic controls and two real LM edits.

## Corpus

| Targets | Material |
|---:|---|
| 900M | Format, including all weighted reading examples |
| 30M | Previous public WSP and generated constructions |
| 20M | Previous single actions and correction paths |
| 16M | 45,653 new output repairs with one verified solution |
| 16M | 427,180 short-turn action prompts, including isolated stops |
| 18M | 174,538 distinct signed readout interventions |

The last 50M replace 49,103 additional web windows with their unused ends
preserved. All eight partitions were compared against both parent mixes;
no changed window crossed the previous overlay or weighted reading data.
The editor never sees the WeightBench policies, trajectories or evaluation
scores during pretraining.

For each new output repair, enumerate every allowed integer change to the
output layer. Keep only nonconstant truth tables reachable by exactly one
change. Parse the proposed edit and run the network on every Boolean input
to check it. Discard networks matching either external evaluation split.
Four-input networks now appear in training: the larger split still has
held-out questions, but the size alone is no longer out of distribution.

Short examples resample existing training states by remaining depth; they
are **not** 427,180 independent problems. Without prior turns the first
scratch writer failed even the stop action. The new readout tasks present
eight columns on four probes. An answer picks one column and an integer
gain in {-3,-2,-1,1,2,3}. Enumerate all 48 patches, exclude ties and
require lower squared error. Some targets are exact, others ask for a
change on one probe while preserving three others.

## Evaluation

Keep the original stateless, own-history, external WSP, reading and ARC
scores separate. The optional batched Metal reading path reproduced the
original Format and WSP answer totals and all 400 pair decisions for each.

**Two repairs.** Fresh 16 → 128 → 4 ReLU networks, not the two-input
editor. Two different output rows each have a single corrupt weight.
The host locates each affected row and offers eight possible columns,
including the correct one, with four activation probes. The model chooses
a column and signed edit separately for each row. Count the network as
fixed only when all four outputs match exactly on all 64 new inputs.
The held-out inputs and expected outputs never enter the prompt. This is a
controlled inverse problem. Exhaustive arithmetic should solve all of it.

**Control policies.** Use [WeightBench](https://github.com/Aayush-Marasini/WeightBench/tree/8b6c71790a189a5f3482e10f3c270d0d74dd2723),
seed 0, default tasks TR02-CTRL-002 through 004. The upstream builder
trains the task subjects locally, independently of MS-50M. Use the upstream
public probe and hidden evaluator. This is a restricted adapter, **not** a
leaderboard run or a test of autonomous Python programming.

The host draws 48 proposals from a public failure trajectory. Each specifies
an output, eight candidate hidden units, four states, a scale and a requested
change. The model selects the column and gain. Invalid syntax loses the
proposal. The host tests each legal edit on the public failure start, ranking
success, return and then smaller edits. The other two policies choose randomly
or minimize the four-point error exactly. All get the same candidate sets.
Freeze the single best edit per method before any hidden scoring. One weight
is well under the 4% edit budget. Report failures fixed /100 **and** formerly
working episodes broken /100; the latter should be low. The host can select
a useful patch even with random proposals, so success alone does not show a
learned advantage. No model gets hidden episode feedback.

## Reproduction

Use the [first WSP mix](wsp50.md) as the parent rank directory and its
same data paths. Keep generated weights, ranks and task artifacts local.
The editor benchmark needs PyYAML and the pinned WeightBench source.

```sh
python scripts/prepare_editor.py "$WSP_RANKS" "$BOOKS" "$QA" "$OUT/format-editor" "$test" "$DEV" "$ARC"
for task in TR02-CTRL-002 TR02-CTRL-003 TR02-CTRL-004; do
    mkdir -p "$TASKS/$task"
    PYTHONPATH="$WB" python -m weightbench.tracks.tr02_control_lib.job build \
        --task "$task" --art "$TASKS/$task" --seed 0 --out "$TASKS/$task/build.json"
done
python scripts/score_editor.py "$BUILD" --tokenizer "$tok" --weightbench "$WB" --tasks "$TASKS" --report "$OUT/edits.json" --fresh-grid
```

Use the public boot recipe `--format-trial format-editor` on a fresh
preloaded image and the same Q8 comparison commands as the previous run.
Use `--history-only` with a different output file for the history diagnostic.

## Results

Q8 build `16b33b892b1f` versus the previous Q8 scratch build `2dc51d91bf62`.
No fine-tuning on either. These are single runs. The older fine-tuned Q8
model scored 125 and 45 on the two direct WSP tests.

| Test | 50M WSP tokens | 100M WSP tokens |
|---|---:|---:|
| Stateless writes /512 | 0 | 512 |
| Stateless repairs /512 | 0 | 510 |
| Own-history writes /512 | 472 | 512 |
| Own-history repairs /512 | 471 | 506 |
| Direct WSP /600 | 71 | 72 |
| Larger WSP /600 | 21 | 28 |
| Exact reading answers /800 | 303 | 291 |
| Both answers /400 passages | 55 | 57 |
| ARC-Easy four-choice /2,365 | 814 | 844 |

Forcing STOP at zero did not improve the new model. On another 512
programs per task, replaying only its stateless edits on a 21 by 21 grid
gave 512 exact writes and 511 exact repairs with explicit stops. This is
the same restricted family of residual functions, not arbitrary editing.
The new model still constructed zero correct direct networks. Fifty of the
larger truth-table predictions did not produce a nonempty terminated answer.
Against the previous scratch model, the changes in paired reading (+28/-26)
and ARC (+209/-179) are inconclusive (two-sided exact paired p=.892, .141).

All 512 new two-edit prompts and 144 public policy prompts were checked
against the new readout training questions: no exact overlaps. The previous
model produced no valid commands in this new format. The new model emitted
512 legal commands, repaired 59/512 outputs, and fixed both outputs in
5/256 networks. Random patches fixed 12 outputs and no whole networks;
arithmetic fixed all 512 and 256 respectively.

### WeightBench transfer

Each cell is **failures fixed / previously working episodes broken**, each
out of 100. The model used 42, 48 and 46 legal rollouts, respectively.

| Task | MS-50M + host | Random + host | Arithmetic + host |
|---|---:|---:|---:|
| MountainCar | 78 / 0 | 88 / 19 | 99 / 2 |
| Pendulum | 33 / 7 | 33 / 7 | 32 / 14 |
| CartPole | 4 / 1 | 25 / 11 | 21 / 3 |
| Total | 115 / 8 | 146 / 37 | 152 / 19 |

With equal cost per break and gain per fix, net improvement is 107 for
MS-50M, 109 random, 133 arithmetic. This single-seed restricted test shows
no advantage over search with random proposals. It is not an official
WeightBench aggregate score. A useful next ablation would keep the short
correction curriculum but teach a policy to identify a useful intervention
and delegate scalar calculation to a fixed arithmetic tool.

### Runtime

Trainer `781d780`, one public, non-attested FIN-03 8xB300 Spot node.
Training 121.03 s (8.26M targets/s), encrypted return 322.84 s, cache
verification 324.90 s and first local completion 325.40 s from GPU order.
Including CPU staging, 579.99 s, excluding local corpus assembly. The
completion repeated France rather than naming Paris. GPU deletion requested
at 326.49 s. Verified zero instances, no temporary disk or operator key,
and the existing detached disk preserved. Net project balance decrease
after adjustment: $4.36649, not an itemized invoice.
