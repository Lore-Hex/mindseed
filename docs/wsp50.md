# MS-50M as a weight programmer

This experiment asks whether an existing Mindseed language model can
learn both short weight-programming answers and a closed-loop editing
protocol. No pretrained third-party model, teacher API or cloud compute
is needed. The local starting point is the verified Q8
[Format build](format-trials.md) trained by Mindseed on one billion
public tokens. This is **post-training**, not a second pretraining run.
Keep both builds and any exported examples local. Do not ship checkpoints.

## Curriculum

Source: [pprt03/weight-space-programming](https://huggingface.co/datasets/pprt03/weight-space-programming/tree/c5118ea7b80ddc845b95c43202eda8c116898dab),
Apache-2.0 per the dataset card. The scripts check file digests. The two
evaluation files are not inputs to the training program.

| Source | Unique examples | Supervision |
|---|---:|---|
| Public problems with a worked solution | 20,742 | Answer and full worked verification |
| Additional public problems | 16,000 | Answer only |
| Mindseed synthetic editor | 20,449 | Two interaction coefficients, then a write or stop |
| Total | 57,191 | One shuffled pass |

The first two groups come from deduplicating the user prompt after
trimming whitespace. A repeated prompt with conflicting targets is an
error. For construction the training answer field is a truth table, so
the direct answer comes from the final network in the worked solution.
The editor rows come from [wsp.py](../scripts/wsp.py), not from model output.

The model predicts an answer ending in EOS. Worked examples continue
with a natural-language check, including the original boxed answer.
This teaches verification **after** a proposed answer. The direct
score does not demonstrate that the model thought through an explanation
before answering. Long completions continue with up to 128 masked overlap
tokens. Prompts, padding and overlap contribute no loss. Packed examples
share a causal window with EOS/BOS boundaries; they are not block-masked.

## Reproduce

From a Mindseed checkout with training dependencies, the original
MS-50M tokenizer, and a private, verified Format cache entry:

```sh
base=https://huggingface.co/datasets/pprt03/weight-space-programming/resolve/c5118ea7b80ddc845b95c43202eda8c116898dab
data=.local/wsp-hf-c5118ea
test=.local/wsp-test-c5118ea
tok=.local/ms-50m-1b/tokenizer.model
run=.local/wsp50-run1
curl --fail-early -fsSL --create-dirs --output-dir "$data" -O "$base/train.jsonl" -O "$base/traces.jsonl"
curl --fail-early -fsSL --create-dirs --output-dir "$test" -O "$base/eval.jsonl" -O "$base/eval_ood.jsonl"
python -I -B scripts/train_wsp50.py "$data" "$tok" de84a9c9ae4d "$run"
python -I -B scripts/score_wsp50.py "$test" "$tok" --build-id de84a9c9ae4d --device cpu --report .local/wsp50-baseline.json
python -I -B scripts/score_wsp50.py "$test" "$tok" --run "$run" --report .local/wsp50-score.json
```

Substitute the local verified Format build ID if it differs. Use a fresh
output directory and report paths. The checkpoint is a local PyTorch
state dictionary, not a published model or a drop-in GGUF cache entry.

## Scoring

- Each public split contains 100 examples of each of six types. The
  larger split has four inputs and five to eight hidden units. Neither
  split has a trimmed prompt in common with training.
- This is a local direct-answer protocol, not the upstream Qwen harness.
  Decode greedily, up to 48 tokens (384 for construction). Missing EOS
  counts as a miss. Accept whitespace differences and an optional box.
  No answer selection, retries, or access to the evaluator during decoding.
- Repair must match the specified edit and pass all binary inputs after
  applying it. Construction requires valid shapes, integer weights within
  bounds, and an exact truth table on all binary inputs. Generated text
  is never run as Python.
- Separately use the [interactive editor](compiler-bench.md) with the
  same 512 build and 512 repair problems and probe budget. Each response
  is a bounded numeric tool call, not arbitrary code. Success requires a
  stop within eight actions and correct outputs on all 64 fresh inputs.
  This is a two-input subproblem inside a 1,153-parameter network.

## First run

Format Q8 dequantized, 49,297,408 trainable parameters. M4 Max, PyTorch
2.16.0, Metal, seed 831. Training took 3,978.81 seconds (66m19s), or
3,986.28 seconds including input preparation and checkpointing. No
cloud spend. 4,504 optimizer updates, 36,031 packed windows of 1,024
tokens, batch 8, 16,990,224 supervised tokens. No test prompt matches
a trimmed training prompt. No external evaluation examples used for
updates. One seed; this is not an estimate of variance across runs.

Correct out of 100 for each task using the direct protocol above:

| Task | Format | Post-trained | Format larger | Post-trained larger |
|---|---:|---:|---:|---:|
| Forward output | 0 | 26 | 0 | 22 |
| Truth table | 0 | 14 | 0 | 0 |
| Hidden repair | 0 | 17 | 0 | 3 |
| Output repair | 0 | 13 | 0 | 9 |
| Trigger identification | 8 | 55 | 0 | 12 |
| Construct | 0 | 0 | 0 | 0 |
| **Total /600** | **8** | **125** | **0** | **46** |

Format (CPU) produced only 29 nonempty terminated answers across both
splits. Post-training (MPS) produced 1,200. This is partly a format
comparison. Always predicting the modal direct answer per task on the
deduplicated training set scored 35/600 and 13/600. The tuned model
produced just six distinct construction answers on familiar sizes:
valid networks, all wrong. On larger sizes the two distinct answers
failed shape or weight validation. There were only 742 unique construction
prompts in training. More examples and broader sizes are hypotheses to
test, not established fixes.

The tuned model never stopped successfully in either interactive task
(0/512 each). At termination, 140 builds and four repairs had correct
outputs without a valid stop. It did not issue STOP on zero error.
The combined pass contained the one unique STOP state just once, unlike
the small writer's depth-balanced sampling. As a post-hoc diagnostic,
`--compare-stop` also forces a stop when the visible probe residuals
are zero. This recovered 153/512 builds and 31/512 repairs. The hidden
grading queries remain unchanged. Do not report these as autonomous scores.

### Main curriculum proposal

Before packing, the public examples account for 27,214,671 tokens and
the interactive examples for 830,880 (including prompts and delimiters).
At a fixed one-billion-token budget a single pass could replace about
2.8% of the stream, preferably ordinary web text. In a controlled comparison
match actual processed tokens, accounting for padding, overlap and loss
masks. Compare interleaving against a late-only phase, rebalance successful
stops and corrective actions, and measure retained reading and science
accuracy as well as WSP. This run alone does not justify changing the
default recipe.

## Scratch comparison: Format WSP

This is a separate, public-data-only experiment on ordinary Spot hardware,
not an attested build. Random initialization, seed 42, MS-50M (49,297,408
parameters), original 8,192-piece tokenizer, 1,024 context. No checkpoint
is an input to the scratch run. Keep the returned model private and local.

| Targets | Source |
|---:|---|
| 950,000,000 | Unchanged Format positions, including its reading supervision |
| 30,000,000 | Public WSP examples and new four-input constructions |
| 20,000,000 | Single editor actions and multi-step corrections ending in STOP |

The builder checks the pinned WSP evaluation splits for prompt and construction
overlap, and filters worked additions against the reading and ARC exclusions.
It verifies new integer programs on every input. Larger axis errors require
more than one legal write. Every correction path excludes reserved probe
states, fits one window, and ends at zero residual within the eight-turn limit.
The same shorter states (especially STOP) recur. These are not half a million
independent tasks. The larger WSP split is now a **held-out question** test,
not a completely unseen input width for construction.

The packed mix has 43,752 worked/answer prompts and 508,727 action prompts,
including 65,537 generated trajectories. Counts are from packed BOS markers,
not generator candidates. Longer explanations can cross window boundaries.
Replaying the overlay against Format reproduced every rank byte for byte,
including unchanged valid lengths and 3,139,581 weighted reading targets.
The rank-list digest is pinned under `format-wsp` in `bench_8gpu.py`.

Start with [Format partitions](reasoning.md#public-data-trial), the books-only
pack, the **Extract** QA overlay and the source files above. Preparation also
needs pyahocorasick and PyArrow. Evaluation uses the same llama.cpp b13733
Metal ARC scorer and unassisted CPU greedy reading protocol as Format.

```sh
python scripts/prepare_wsp_mix.py "$FORMAT_RANKS" "$BOOKS" "$QA" "$OUT/format-wsp" "$data" "$test" "$DEV" "$ARC"
python scripts/compare_wsp50.py --run "$run" --tokenizer "$tok" --test "$test" --dev "$DEV" --arc "$ARC" --llama "$LLAMA" --report "$OUT/tuned-q8.json"
python scripts/compare_wsp50.py --build-id "$BUILD" --tokenizer "$tok" --test "$test" --dev "$DEV" --arc "$ARC" --llama "$LLAMA" --report "$OUT/scratch-q8.json"
```

The post-trained run starts from Format Q8 and gets an additional supervised
pass. Here it is exported back to Q8 in a temporary local directory for
comparison. The scratch run replaces part of its pretraining and learns
prompts as well as answers. This compares two recipes, not the effect of
training order alone. Neither the extra data nor its timing can be credited
in isolation. Report autonomous editing separately from host-assisted stopping.

### Results

Matched Q8 scoring (Format WSP build `2dc51d91bf62`, trainer `2733756`).
Format is the previously measured base. The post-trained Q8 export scored
one fewer on the larger split than its original unquantized checkpoint.

| Correct | Format | Fine-tuned Q8 | Scratch Q8 |
|---|---:|---:|---:|
| WSP /600 | 8 | 125 | 71 |
| Larger WSP /600 | 0 | 45 | 21 |
| Reading answers /800 | 320 | 2 | 303 |
| Both answers on a passage /400 | 65 | 0 | 55 |
| ARC-Easy, four choices /2,365 | 864 | 677 | 814 |
| Stateless write, exact and stopped /512 | 0 | 0 | 0 |
| Stateless repair, exact and stopped /512 | 0 | 0 | 0 |
| Force stop at zero: write /512 | - | 155 | 0 |
| Force stop at zero: repair /512 | - | 32 | 0 |

Scratch versus Format gained 25 reading pairs and lost 35 (exact paired
p=0.245), gained 174 ARC questions and lost 224 (p=0.014). Against tuned
it gained 55 pairs and lost none, gained 453 ARC questions and lost 316.
Unadjusted comparisons, one run. The scratch model got only 1/100 standard
and 0/100 larger construction questions right.

### Additional history test

The trainer presents whole correction paths, whereas the original tool
benchmark gives a fresh context every turn. A standalone zero residual
elicited another write. After 64 correct demonstration prefixes the same
zero state elicited 64 stops. This motivated a separate, post-hoc diagnostic:
run each comparison command again with `--history-only` and a fresh report
path. Keep each episode's own probe observations and decoded commands in
the original BOS/answer/EOS format. No reference edits, hidden queries,
forced stopping or updates to the model. Same Q8 digests and task seeds.

| Exact and stopped with own history | Fine-tuned Q8 | Scratch Q8 |
|---|---:|---:|
| Write /512 | 0 | 472 |
| Repair /512 | 0 | 471 |

The scratch writer stopped incorrectly 15 and 11 times respectively.
An independent replay of its generated edits summed their ReLU responses
on all 441 integer points in [-10,10] squared and checked for an explicit
stop. It reproduced 472 and 471. This is a narrow two-input editing task,
not evidence for arbitrary model programming. Replicate on new families
before extrapolating. Do not replace the original stateless scores.

### Run accounting

One FIN-03 8xB300 Spot run at $48/hour. CPU staging to GPU order 281.82 s;
training 121.90 s (8.20M targets/s); encrypted download complete 326.65 s,
verified local cache 327.60 s, first Mac CPU completion 327.82 s from GPU
order. Cold total 609.63 s excluding local corpus preparation. Missed five
minutes. The first completion repeated the question rather than naming Paris.
Deletion was requested at 328.84 s. Both VMs, the new 100 GB disk and the
temporary operator key were verified absent. Original detached disk retained.
Runtime estimate $4.39 for both machines. Net project balance decrease
after the prepaid adjustment $4.39698, not an itemized invoice.
