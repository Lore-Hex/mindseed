# Write a circuit, find a counterexample, revise the weights

MS-100M can turn **eight short English instructions** into a small recurrent
network. Give it tests, and it can correct its own program. The compiled
circuit runs without a language model, prompt, reference or solver.

The [subtractor](subtract.txt) missed a test on the first attempt. One
revision fixed it. The [adder](adder.txt) worked immediately. We saved the
two 98-scalar programs locally, reloaded them in another process, and got
4,096/4,096 random 48-bit cases correct for each (seed 44123). For example,
256 minus 1 gave 255. Arithmetic wraps at the input width.

## The original test

We used [the same 14,397 unseen machines](../writer/README.md) and the same
43,200-machine training pool. Each machine has two binary inputs, one
output bit and one bit of memory initially zero. The split holds out four
entire families of first-output behavior. It also excludes the seven named
rules from both pools. All three columns below refer to the **same fresh
MS-100M drafts**, with no English and no extra labeled data. The original
input already contains every visible three-bit example.

| Method | Exact programs | Accuracy |
|---|---:|---:|
| [Historical single pass](../writer/induction-family.json) | 4,808 | 33.4% |
| [Fresh single pass](expanded-paired.json) | 5,901 | 41.0% |
| Eight retries without failure details | 6,069 | 42.2% |
| One counterexample-guided revision | 8,732 | 60.7% |
| Four revisions | 10,345 | 71.9% |
| Eight revisions | **10,588** | **73.5%** |

That's **4,687 more correct programs** versus the matched first pass and
4,519 more than blind retries. The historical comparison is +40.1 points,
but only +32.6 points are attributable to revision in the paired run.
The earlier run saved scores, not the trained adapter. Retraining with
the same settings and seed did not reproduce the exact score on Metal.
We used one fresh run; this is not a multi-seed estimate. We inspected
the same test split across iterations. Treat these as exploratory results.

The extra seven named checks (add, subtract, reverse subtract, XOR, OR,
AND and copy) went from 5/7 to 7/7. Neither named rules nor aggregate bit
accuracy are representative substitutes for the full family test.

## Giving the writer English

Each clause specifies a condition on the two switches and the flag, a digit
to print, and an action on the flag. For example:

> Print zero and raise the flag whenever the flag is down and only the right switch is on.

This is **a full behavioral specification**, not a request like "learn
subtraction." It gives more information about the intended state machine
than the trace-only input. We used the same 14,397 tasks and scored the
[final English writer](expanded-paired.json) separately.

| Description | First pass | Blind retries | With verification |
|---|---:|---:|---:|
| Mixed familiar styles | 58.4% | 60.1% | 91.3% |
| Single familiar style | 80.6% | 81.5% | 95.5% |
| Unseen condition-first template | 82.2% | 82.9% | 96.7% |
| Unseen action-first template | 83.6% | 84.0% | 96.9% |
| Independent Neon grammar | 48.0% | 49.7% | 85.2% |
| [Wrong description](shuffled.json) | 0% | 0% | 3.8% |

The two withheld templates share words and fragments with training but
none of their 64 complete sentences. We saw their aggregate scores while
improving the training generator. Neon wrote its separate grammar without
seeing the training templates; 16 of its 32 sentences match training text.
The wrong-description control rotates the mixed-English drafts by one
task, then runs the same verifier against the intended problem. A useful
draft matters. The verifier alone is not doing all the work.

We also changed only one next-flag instruction, holding sentence order
and template fixed. On 7,197 such pairs, both programs were correct on
5,622 pairs before and 6,680 after verification (single familiar style).
For Neon those counts were 2,974 and 5,378. A verifier is essential for
unfamiliar wording. We did not test arbitrary English, larger state spaces,
or editing reasoning inside a general language model.

## How it works

1. [Trace writer](../../../scripts/induce_machine.py) or
   [English writer](../../../scripts/spec_writer.py) produces all 98 weights.
   The English encoder reads actual SentencePiece tokens, not rule IDs.
   The first 11 MS-100M blocks encode each sentence. A learned layer pools
   the sentence features and the final transformer block and readout write
   the circuit. The frozen text features can be cached. Training uses the
   results of running the generated weights, not reference weight labels.
2. [The checker](../../../scripts/machine_witness.py), adapted from
   Neon's code, searches reachable pairs of candidate and reference states.
   The shortest failure provides just the input symbols and visible output.
   If none exists, the hard-thresholded circuit is equivalent at **every**
   finite input length. Already verified programs stop immediately.
3. [The repair adapter](../../../scripts/revise_machine.py) sees the
   candidate's own transitions, path and expected last digit. A shared
   small network predicts a residual per input/state pair. MS-100M generates
   four sets of parameters per address, blended using the residual policy
   into two hidden units per address and two shared biases. This replaces
   the full program. No analytical solver, gradient step, ground-truth
   transition table or hidden reference state is given to the repairer.
   These are **separately trained adapters** on one base, not a single
   general-purpose chat checkpoint.
4. [The harness](../../../scripts/bench_revision.py) allows at most eight
   revisions. Blind retries use the same repair adapter, candidate, noise
   schedule and acceptance test with the failure inputs masked. First
   retries are deterministic. Subsequent attempts add noise matched per
   task. Scores count whole equivalent programs, not isolated output bits.

The user-facing [command](../../../scripts/program_english.py) doesn't need
a reference implementation. It uses a file containing all 64 three-bit
examples. These cover 84 distinct nonempty prefixes. Two deterministic
two-state machines that disagree have a distinguishing prefix of length
at most three. For an arbitrary file we check coverage and consistency
but cannot certify the user's intent beyond the examples. No private
program can be saved through the command unless every example matches.

## Reproduce

Use a private checkout with the [original setup](../writer/README.md),
training extras including SentencePiece, and safetensors. Set BUILD to a
local MS-100M format-restarts Q8 build ID. Use Bash. The example calls no
cloud services. All measurements here are local Mac GPU training loops,
not full model pretraining or cold startup.

```bash
run() {
  python -I -B "scripts/$1.py" --build "$BUILD" \
    --tokenizer .local/ms-50m-1b/tokenizer.model "${@:2}"
}
out="$(mktemp -d)"
data=data/wsp100/verified-programs
run induce_machine --family --save "$out/base.safetensors" --report "$out/base.json"
run spec_writer --varied --expand --steps 5500 \
  --save "$out/expanded.safetensors" --report "$out/expanded.json"
run revise_machine --local --preserve --replay --initial "$out/base.safetensors" \
  --save "$out/replay.safetensors" --report "$out/replay.json"
run bench_revision --initial "$out/base.safetensors" --english "$out/expanded.safetensors" \
  --repair "$out/replay.safetensors" --outside --report "$out/paired.json"
run program_english --english "$out/expanded.safetensors" --repair "$out/replay.safetensors" \
  --spec "$data/subtract.txt" --checks "$data/subtract.cases" \
  --left 0000000100000000 --right 0000000000000001 --save "$out/private.safetensors"
```

For the wrong-description experiment replace `--outside` with `--wrong-spec`
and use a fresh path. To run a draft without verification omit the checks,
repair adapter and save flags. Supply eight sentences, one per line. Input
and output strings are displayed most significant bit first. Circuits run
least significant bit first. The checks file has two inputs and the desired
output per line. Keep the resulting private weights out of Git.

## Iterations and data

| Report | English training | Repair training | Trace exact after 8 |
|---|---|---|---:|
| [First](first.json) | 3 templates, 3,000 steps | whole program, 3,000 | 7,255 |
| [Local](trace-local.json) | none | local, 2,500 | 8,736 |
| [Preserve](varied-paired.json) | varied, 4,200 | local + preserve, 3,000 | 8,941 |
| [Replay](replay-paired.json) | varied + align, 4,200 | local + preserve + replay, 3,000 | 10,588 |
| [Expanded](expanded-paired.json) | varied + expand, 5,500 | same replay adapter | 10,588 |

The preserve loss discourages changing unrelated transitions of the draft.
Replaying already-correct shorter prefixes helped most. The alignment
experiment made unseen wording worse. Expanded training instead mixes
2,432 distinct sentences and alternates uniform and mixed styles.
The scripts regenerate all synthetic data. [Training records](training.json)
include the seeds, build digest and losses. On this machine the trace,
expanded English and final repair training loops took 63.3, 34.5 and 65.9
seconds respectively. No checkpoints or weights are distributed.

Published evaluation files losslessly pack the script's bitstrings as
hexadecimal (`draft_hex`, `feedback.hex`, `blind.hex`). Read high bit first
and ignore the three trailing padding bits. Order follows the seeded family
split. Depth counts refer to the shortest remaining witness; fixing a
witness's last bit does not necessarily fix the whole circuit.

Next experiments suggested by the Neon review: retain a history of previous
counterexamples, test whether a deliberately false correction changes the
program, and collect human paraphrases before training. A larger benchmark
should reserve entire tasks and phrasings until model selection is over.
