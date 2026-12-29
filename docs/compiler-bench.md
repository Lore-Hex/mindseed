# Can a small model write another model's weights?

Yes for a narrow class of synthetic tasks. **Do not replace the language
model or its training loop.** The strongest compiler beat an inexpensive
rule on three-input majority but failed on three-input parity. It was
roughly tied on unseen five-input majority and dense linear classification.

## Mac Studio results

M5 Ultra, 512 GB, PyTorch 2.16.0, MPS. Each 9,861,761-parameter compiler
trained from scratch. Given 64 labeled examples of a new Boolean function,
it emits all 1,153 parameters of a 16-input, 64-hidden-unit ReLU classifier
in one forward pass. Only those parameters and fresh inputs go into the
child. No adaptation or task ID at test time. No checkpoint is written.
The child can run on CPU without the compiler, training examples, or
preprocessing. These are synthetic binary inputs, **not natural language**.

Accuracy in percent, mean of two equally sized, fresh-seed comparisons.
Each seed uses 1,024 episodes per family and 64 disjoint query inputs per
episode. Query inputs within an episode share a function. Do not treat
all predictions as independent evidence for a new algorithm.

| Compiler input | Copy | Majority 3 | Parity 2 | Linear | New pairs | Majority 5 | Parity 3 | Seconds (two seeds) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Single correlations | 99.98 | 93.19 | 50.62 | 81.83 | 50.63 | 86.87 | 50.22 | 6.83 / 6.68 |
| Add pair correlations | 99.97 | 93.08 | 50.21 | 81.79 | 50.66 | 86.84 | 49.87 | 8.37 / 11.72 |
| Order the inputs | 100.00 | 96.15 | 100.00 | 82.56 | 100.00 | 85.28 | 49.75 | 11.69 / 11.75 |
| Also orient signs | 100.00 | 97.59 | 100.00 | 82.61 | 100.00 | 84.85 | 49.80 | 11.69 / 11.76 |
| Use ridge coefficients for singles | 100.00 | 99.87 | 100.00 | 87.69 | 100.00 | 92.72 | 50.03 | 12.13 / 12.14 |
| Simple rule, no compiler | 100.00 | 96.76 | 100.00 | 87.90 | 100.00 | 92.73 | 50.11 | Not timed |

- Training: 2,000 updates of 128 episodes (256,000 tasks), evenly split
  among copying a signed bit, signed majority of three bits, two-bit
  parity and random linear separators. Training may repeat functions.
  New pairs use the eight coordinate pairs excluded from parity training;
  majority of five and parity of three are unseen task families.
- All compilers see a fixed summary of labeled examples. Ordering moves the
  most strongly associated inputs first. Orientation flips their signs.
  The inverse transforms are folded into the generated first-layer weights.
  The final variant explicitly uses a linear fit on the support set.
  The compiler did **not** discover these operations unaided.
- The simple rule picks a singleton or product of two bits if it perfectly
  matches the support labels up to sign. Otherwise it uses linear ridge
  regression with regularization 1. This accounts for the parity shortcut.
  Swapping generated weights between unrelated episodes produced 49.7-50.4%
  accuracy across the final comparisons.
- Timings use the script's monotonic clock from the first training batch
  through CPU grading; exclude SSH, package installation and model creation.
  No paid GPU. Earlier exploratory seeds informed the design and are not
  pooled into this table. The comparison is exploratory, not a blind test.
- The clearest next question is whether a learned compiler can handle a
  task whose solution is not already easy to read from the input summary.
  For these particular tasks use the simple baseline unless the majority
  improvement matters.

## Reproduce

Run [compiler_bench.py](../scripts/compiler_bench.py) with PyTorch.
The script prints JSON including timing and metrics for each variant.
Use `--device cpu` for a functional check without Apple Metal.

```sh
python -I -B scripts/compiler_bench.py --device mps --seed 278 --eval-seed 135692 --eval-tasks 1024
python -I -B scripts/compiler_bench.py --device mps --seed 511 --eval-seed 221080 --eval-tasks 1024
```

This is separate from [seeding attention in a language model](induction-and-reading.md).
Neither requires distributing a pretrained weight file.
