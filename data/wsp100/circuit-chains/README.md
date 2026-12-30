# Can MS-100M repair several interacting neural circuits?

The most effective change on the [old two-state task](../verified-programs/README.md)
was to replay the entire history of visible counterexamples when picking
a repair. On three linked circuits, deciding *where* to make the change
remains hard. More attempts alone did little there.

## Exact programs

A success means the emitted, thresholded neural circuit is equivalent to
the reference for **every finite input length**, starting from state zero.
The [verifier](../../../scripts/machine_witness.py) searches reachable
pairs of states. It either proves equivalence or returns a shortest input
and the expected output digits, never the target's internal state or wiring.
The search stops on success. A timeout in the search budget is a miss.

| Task | Draft | Latest failure only | All failures | All, larger budget |
|---|---:|---:|---:|---:|
| Two states, examples only (14,397) | 5,901 | 11,682 | 13,661 (94.9%) | 14,264 (99.1%) |
| Four states, familiar English (2,048) | 2,048 | 2,048 | 2,048 (100%) | not run |
| Four states, new wording (2,048) | 1,782 | 1,895 | 1,905 (93.0%) | not run |
| Two linked circuits, four states (2,048) | 725 | 1,679 | 1,739 (84.9%) | 1,802 (88.0%) |
| Three linked circuits, eight states (2,048) | 441 | 1,224 | 1,296 (63.3%) | 1,361 (66.5%) |

Standard: at most **six proposals per round, eight rounds**. Larger:
12 per round, 16 rounds, four times the maximum number of proposals.
Each round receives at most one new counterexample. Within each pair
we hold the drafts, proposal schedule and verifier budget fixed. Scoring
all previous examples requires more work than scoring just the last.
It is a search improvement, not an increase in unaided first-pass accuracy.

On the original examples-only split, [one proposal](single.json) per round
got 10,610 vs 10,678, a gain of just 68. With six proposals, replay
gained 1,979 exact programs. The previous 10,588 result replaced the
incumbent unconditionally. These are the same 14,397 machines, not a
new blind test or a direct comparison to an earlier 33.4% training run.

The [confirmation run](confirmation.json) uses seed 327147 for the new
tasks. [Four-state repairs](four.json) use the same inputs. [Larger chains](larger.json)
and the [larger examples-only run](wide.json) use the expanded budget.
The examples-only split is fixed regardless of evaluation seed.

## What the model actually does

- [Four-state writer](../../../scripts/dial_writer.py): a new adapter
  on the existing MS-100M format-restarts build. The first 11 blocks
  encode 16 shuffled English clauses, one for each switch pair and
  dial position. The last block and learned heads produce 259 real
  parameters: 32 tanh units, one output bit and two memory bits.
  Training labels identify which current condition a sentence describes;
  the action loss uses visible one- and two-step digits after resetting to
  each dial position. The sentences themselves name the next position.
  There are no reference weight labels. The [training loop](train.json)
  took 26.4 seconds locally on Metal (3,500 batches of 64, excluding base
  loading and text encoding). This is adapter training, not pretraining.
  Search flips low-confidence latent choices along the failing path and
  re-emits weights. This is a heuristic, not another learned repair model.
- [Cascades](../../../scripts/circuit_search.py): the existing English
  writer gets eight clauses per stage. Each 98-weight network replaces the
  left bit for the next network; the right bit passes through. Each keeps
  its own memory. The existing neural repair adapter gets a short trace
  of a proposed faulty stage, not the reference stage. For delayed faults
  we try changing one earlier wire bit in the draft, then replay downstream.
  A change that explains the observed output suggests a local repair.
  Only the full system's external behavior is verified.
- **Replay**: retain every failed input and its expected output prefix,
  including repeats. Rank proposals and incumbent by broken traces, then
  total incorrect digits. A better aggregate score can still break an
  individual previously correct example (`regressed` counts these selections).
  For chains only, ties prefer preserving high-margin draft decisions.
  On the confirmation three-stage run this moved full-history results
  from 1,033 to 1,296. It hurt the examples-only task (13,661 to 13,557).

The [benchmark](../../../scripts/bench_cascade.py) rejects behaviorally
redundant states and duplicate machines within each new cohort, including
state renamings. The native writer holds out XOR, OR, AND and copy-left
first-digit mappings and tests two unseen template combinations in addition
to six familiar templates. Chains draw each stage from the original
held-out families, not necessarily a new family of whole systems.
Seeds need not give disjoint sets. These are synthetic, fully specified
rules, not open-ended instructions, general software, or edits to an LLM's
reasoning. We reused the old test set for development.

## Reproduce locally

Use Bash and follow the [previous setup](../verified-programs/README.md#reproduce)
through the three training commands. Keep the same `run` function, `BUILD`,
and private `out` directory. Use new paths for every report and checkpoint.

```bash
run dial_writer --save "$out/dial.safetensors" --report "$out/train.json"
trace=(--initial "$out/base.safetensors")
chain=(--english "$out/expanded.safetensors" --repair "$out/replay.safetensors")
dial=(--dial "$out/dial.safetensors")
run bench_cascade "${trace[@]}" "${chain[@]}" "${dial[@]}" --seed 327147 \
  --confidence --localize --report "$out/confirmation.json"
run bench_cascade "${dial[@]}" --seed 327147 --report "$out/four.json"
run bench_cascade "${chain[@]}" --seed 327147 --confidence --localize \
  --width 12 --rounds 16 --report "$out/larger.json"
run bench_cascade "${trace[@]}" --repair "$out/replay.safetensors" \
  --width 12 --rounds 16 --report "$out/wide.json"
```

Example: compute `x + 3*y` modulo the input width from a single
[four-state specification](triple.txt) or three copies of the adder.
Both printed `00101000` (40) for 7 and 11 without repairs. Each saved
program also passed 4,096 pairs of 48-bit operands after reloading without
the writer (torch integer draws, seed 82104). This particular chain needs
only four distinguishable states, so it would not qualify for the
eight-state benchmark.

```bash
demo=data/wsp100/circuit-chains
adder=data/wsp100/verified-programs/adder.txt
inputs=(--reference "$demo/triple.json" --left 00000111 --right 00001011)
run program_english "${dial[@]}" --spec "$demo/triple.txt" \
  "${inputs[@]}" --save "$out/dial-demo.safetensors"
run program_english "${chain[@]}" --spec "$adder" --spec "$adder" --spec "$adder" \
  "${inputs[@]}" --save "$out/chain-demo.safetensors"
```

The [reference](triple.json) has one column per input pair 00, 01, 10,
11 with one `[digit, next_state]` pair per state. Inputs are displayed
most significant bit first and processed least significant bit first.
A reference is a separate specification for the verifier, not an input to
the reader. Without a reference, the CLI can show an unverified draft but
will not save it. A single two-state writer can still use `--checks`.
Keep all numeric artifacts private. This directory contains only source
examples, training metrics and evaluation records.

## Development records

- [Draft](draft.json) and [matched](matched.json): seed 983702, before
  localizing delayed failures or breaking ties by confidence.
- [Fresh](fresh.json) vs [localized](localized.json): seed 639821, with
  confidence and history. Localizing earlier failures improved three stages
  from 1,187 to 1,277 on the same 2,048 targets.
- Each curve starts at the unaided draft. The final `mask` is a hexadecimal
  integer with the first task in the highest bit. Recover it in seeded
  order using `bin(int(mask, 16))[2:].zfill(count)`. Unlike the older
  dataset, there is no trailing byte padding. Early reports without a
  `localize` flag used no localization; the early native records include
  only the draft (before adding native search). Timings in search arms
  exclude encoding and draft generation.
