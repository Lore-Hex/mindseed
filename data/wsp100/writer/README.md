# Can MS-100M write weights without calling the solver?

Yes, in two restricted settings. **Keep the numerical solver for factual
edits.** The more interesting positive result was writing tiny recurrent
networks from input/output examples. We have not shown that the writer can
install a new reasoning skill in a language model.

These are separate local adaptations of the same [MS-100M Q8 build](../restarts/README.md),
not abilities of the original chat model. We replaced its text input and
output with numeric layers, trained those and the final transformer block,
and froze the earlier blocks. We did not train from scratch again. No
solver-generated weights, actions or intermediate states were training
labels. The loss measures what the proposed weights do on new inputs.

## Editing real language models

We gave an editor 12 new fictional records, two fields per subject. It
could see the corrections and calibration examples. It could not see the
grading prompts, generated responses to them, or retention scores. Both
[subject checkpoints](subjects.json) were held out of editor development.
Both received the same facts. This is 12 facts, not 48 independent facts.

| Subject | Unedited | Fixed program | Learned writer | Numerical solver | Unrelated answers right: before / writer / solver |
|---|---:|---:|---:|---:|---:|
| [SmolLM2-360M-Instruct](smol360-facts.json) | 0/24 | 15/24 | 15/24 | 18/24 | 11 / 5 / 10 of 12 |
| [Qwen3-0.6B](qwen3-facts.json) | 0/24 | 15/24 | 16/24 | 17/24 | 12 / 9 / 12 of 12 |

The writer got 17/24 direct questions and 14/24 rewrites exactly right.
It answered "Vera Lin" for the founder of Marchlight Rail on Qwen3,
but replied "Farport" (the headquarters) to "Who started Marchlight Rail?"
Across both subjects the writer broke **10 of 23 previously correct**
controls and gained one new correct control. The solver broke one. Mean
loss on 200 WikiText paragraphs increased by 0.0166 and 0.0215 nats
respectively for the writer, versus 0.0059 and 0.0114 for the solver.

[The writer](../../../scripts/weight_writer.py) receives 16 summary numbers
per target token, including how far its score trails the best alternative
and how separated the relevant activations are from protected examples.
It emits eight lines of signed coefficients per row. A fixed interpreter
combines two registers, three directions and three matrix products, then
rescales the result into a weight change. A zero program changes nothing.
There is no solve, subject backpropagation or fallback in this path.
The hand-designed operations supply substantial structure; the model
does not write arbitrary code or choose which layer to edit.

[The harness](../../../scripts/bench_writer.py) gives each method a fresh
copy of the subject's output layer and restores the original afterward.
The fixed baseline uses the writer's average program on synthetic tasks,
with the same subject-dependent operands. It trails the adaptive version
by only one exact answer. The [ridge baseline](../fact-edits/README.md)
fits and refines using the same records and replay sources with its own
preservation weights. Both used 27 batched requests per fact experiment.
Scoring uses greedy generation (12 new tokens), ignoring case, outer
whitespace and final periods/exclamation marks. This is not an official
OpenWSP score.

We developed on Qwen2.5-0.5B with the [earlier records](../fact-edits/pairs.json).
The [plain](plain.json) 350-step editor got [9/24](dev-plain.json).
The [structured](structured.json) 850-step editor got [10/24](dev-structured.json)
and kept more controls correct. We selected the latter before testing.
It trained 7,252,360 parameters in 49.1 seconds on Metal. Four in five
batches simulated correlated multi-token answers and a shared stop token.
Neither recipe used real LM activations for training.

### Did the edit teach reasoning?

Not reliably. Each task gave 128 demonstrations and 64 new pairs of
questions. A pair changes the correct answer from A to B or vice versa.
We used two-digit numbers for support and three-digit numbers for testing.
The routing task also changes names. No grading-time tool or examples.

| Task | Writer exact /128 | Solver exact /128 | Both questions correct /64: writer vs solver |
|---|---:|---:|---:|
| [SmolLM2, larger number](smol360-compare.json) | 64 | 64 | 0 vs 0 |
| [Qwen3, larger number](qwen3-compare.json) | 64 | 94 | 0 vs 30 |
| [SmolLM2, person to desk to room](smol360-route.json) | 58 | 71 | 2 vs 8 |
| [Qwen3, person to desk to room](qwen3-route.json) | 64 | 72 | 0 vs 12 |

The reports also include forced A/B scores. A constant answer gets 64/128
but never both sides of a pair. Changing output rows can improve formatting
without teaching the underlying computation.

### Unseen synthetic networks

On [64 networks per family](networks.json), neither widths nor class
counts occurred in training. We classify by the normalized score changes
on fresh examples, not by generated text. The last column of each method's
per-network pair is a loss that also penalizes changes on unrelated inputs.

| Feature map | Mean program | Writer | Ridge | Rescaled ridge |
|---|---:|---:|---:|---:|
| ReLU, width 160, 6 classes | 2263 | 2284 | 2291 | 2279 of 2304 |
| Sine, width 224, 10 classes | 3836 | 3840 | 3831 | 3838 of 3840 |

The writer won on sine and lost to ordinary ridge on ReLU, including on
the loss. The small differences near saturation do not establish an
advantage on arbitrary networks.

## Writing whole algorithms

In a separate experiment the output is **all 98 weights and biases**
of a recurrent circuit. At each step it sees two input bits and one
state bit, runs 16 tanh units, emits a digit and updates its state.
The initial state is zero. Inputs arrive least significant bit first;
arithmetic wraps at the input width. Training uses soft state probabilities.
The generated network runs on its own with hard thresholds. No examples,
writer, rule ID or reference implementation are needed to execute it.

The grader follows every reachable pair of learned and reference states
on all four possible input pairs. Any disagreeing output fails. Otherwise
the finite check establishes equivalence for every finite input length for
that thresholded transition table, not just random examples.

1. [Four training operations](../../../scripts/write_machine.py).
   With 12 five-bit examples per operation, the [first run](machine.json)
   wrote 27/32 adders and 6/32 subtractors that passed all sampled 48-bit
   cases. With [adjacent I/O counts and more training](adjacent.json),
   512/512 fresh circuits passed exhaustive checks for addition, subtraction,
   XOR and OR. But [a lookup among the four known operations](novel.json)
   also succeeded on all 512 in a second audit. The frozen writer got
   **0/384** on reverse subtraction, AND and copy. Recognition sufficed.
2. [Diverse machine training](../../../scripts/induce_machine.py).
   We enumerated all 65,536 binary tables for this wiring, discarded
   unreachable or indistinguishable second states and removed the named
   arithmetic machines. For each task the writer sees outputs for **all
   64 three-bit input pairs**, compressed to 84 distinct prefix positions.
   Only visible outputs are provided. Training scores new five-bit inputs.
   This is sufficient information to identify these machines exactly with
   a specialized deterministic algorithm. It is not few-shot discovery
   from a natural-language instruction.

| Split | Training pool | MS-100M equivalent | Small MLP equivalent | Named operations, MS / MLP |
|---|---:|---:|---:|---:|
| Random unseen machines | 55,549 | [1,962/2,048 (95.8%)](induction.json) | [2,004/2,048 (97.9%)](mlp.json) | 7 / 7 of 7 |
| Unseen first-digit mappings | 43,200 | [4,808/14,397 (33.4%)](induction-family.json) | [4,568/14,397 (31.7%)](mlp-family.json) | 7 / 5 of 7 |

The second split was a follow-up, not a prespecified benchmark. It excludes
all machines whose first output as a function of the two input bits matches
any named operation. Both runs start again from the original backbone.
The seven separate checks are add, subtract, reverse subtract, XOR, OR,
AND and copy. The smaller network missed addition and reverse subtraction
on the harder split. It is a 112,738-parameter MLP trained from scratch
on the same episodes. Training loops alone took 69.7 / 73.3 seconds for
MS-100M and 8.7 / 8.5 seconds for the MLP. One seed per condition. The
transformer is not necessary for this task.

## Reproduce locally

Follow the [fact editor setup](../fact-edits/README.md) for the training
extras, local Q8 build, tokenizer, Transformers, safetensors, DuckDB and
WikiText. Put just the five pinned files for each new subject from
[subjects.json](subjects.json) in its own directory. Use fresh private
output paths. The default device is MPS. The scripts accept CPU and CUDA
but those were not measured. Scores and times can differ across devices.

```sh
writer() {
  python -I -B "scripts/$1.py" --build "$BUILD" \
    --tokenizer .local/ms-50m-1b/tokenizer.model "${@:2}"
}
out="$(mktemp -d)"
writer weight_writer --structured --steps 850 --out "$out/structured"
writer bench_writer --writer "$out/structured" --report "$out/networks.json"
for subject in smol360 qwen3; do
  for task in facts compare route; do
    writer bench_writer --writer "$out/structured" --subject "$subject" \
      --model ".local/$subject" --wiki .local/ow-wiki.parquet --task "$task" \
      --report "$out/$subject-$task.json"
  done
done
writer write_machine --report "$out/machine.json"
writer write_machine --adjacent --steps 2000 --report "$out/adjacent.json" \
  --save "$out/private.safetensors"
writer write_machine --adjacent --audit-only "$out/private.safetensors" \
  --report "$out/novel.json"
writer induce_machine --report "$out/induction.json"
writer induce_machine --family --report "$out/induction-family.json"
python -I -B scripts/induce_machine.py --tiny --report "$out/mlp.json"
python -I -B scripts/induce_machine.py --tiny --family --report "$out/mlp-family.json"
```

Use Bash for the function. For development use `--task dev --subject dev`
with Qwen2.5 and the same WikiText file. Omit `--structured --steps 850`
for the first editor. Input generators, records, seeds, scoring and splits
are in the scripts. Reports include errors and per-example or per-machine
scores; the published LM reports omit generated coefficient arrays.
Keep all checkpoints, adapters and patches private. These experiments
do not change the default editor or the USB launcher.
