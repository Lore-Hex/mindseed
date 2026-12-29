# MS-50M: does the answer follow the evidence?

**Test counterfactual reading before changing the architecture again.**
The [six paid comparisons](format-trials.md) did not beat Format on both
reading and science. The best reading variant added one complete passage,
with 32 wins and 31 losses, and dropped 19 ARC questions. This is not a
ceiling on the model. These are one-seed comparisons on reused items.

We asked Neon separately to design a curriculum and to program a skill
directly into the decoder. The measurements below are local CPU experiments.
See also the [9.86M hypernetwork experiments on a Mac Studio](compiler-bench.md)
and the [two public MS-50M training runs](format-trials.md#induction-and-curriculum).

## Evidence swaps

Each of 64 stories in each family has two versions. Swap the objects but
keep the question, vocabulary and sentence structure fixed. Alternate which
person the question targets. For example, if John has the ball and Mary
has the key, reversing the assignments must change the answer to "What
does John have?" In the second task the person and object are linked
through a location instead. No missing facts or refusal questions.

| Cached Format Q8 | Correct /128 | Both versions right /64 | Same answer after swap /64 |
|---|---:|---:|---:|
| Direct ownership | 70 | 15 | 40 |
| Match by place | 0 | 0 | 56 |

These are full greedy answers (up to 16 tokens), using our SQuAD
normalizer. A changed answer can still be wrong. These are **two
templates**, not an intelligence score. A failure may involve producing
a short answer as well as extracting it. Treat both as diagnostics, not
training materials or a new primary benchmark.

## Programming weights from source

[Offline probe](../scripts/weight_program.py): generate a fresh decoder
of the MS-50M shape, **not** an edit of Format. Give each token a seeded
64-bit code. In block 0 a rotary attention head copies the previous token.
In block 1 four heads match that copy to the current token and retrieve
its successor. The other ten blocks pass residuals through. No gradient
steps, trained weights, or answers are used. The result is a special-purpose
circuit, not a trainable initialization as written.

Sample distinct random token IDs, put the key-value pairs in the prompt,
repeat one key, and predict the next token. Each key position is queried
equally often. Use all 8,192 logits for top-1. Also report the much easier
restricted score among just the listed values. Each cell is out of 128,
**top-1 / restricted**. Scores use PyTorch after reloading Q8 GGUF.

| Task | Format | Circuit |
|---|---:|---:|
| 4 adjacent pairs | 8 / 66 | 128 / 128 |
| 16 adjacent pairs | 7 / 68 | 128 / 128 |
| 64 adjacent pairs | 15 / 49 | 128 / 128 |
| 16 pairs with a shared delimiter between key and value, including query | 0 / 29 | 1 / 3 |

Removing block 0's copy output reduced 16-pair recall to 1 / 6.
The circuit scored **0/256** on the English questions. This is proof
of narrow programmable behavior surviving export, not of transfer.
A separate native llama.cpp b13733 CPU smoke completed
`red key blue book green coin blue` with `book`. It did not grade the table.

Reproduce locally with the pinned MS-50M base tokenizer. The scratch
GGUF lives only in a temporary directory. Skip the optional build ID or
absolute llama.cpp directory to omit that comparison or smoke.

```sh
python -I -B scripts/weight_program.py "$BASE" --build-id "$FORMAT_BUILD" --llama-dir "$LLAMA_DIR"
python -I -B scripts/contrast_pilot.py --groups 4
```

The script now includes an additional 128-pair transfer check. Use
`--reference-only` with `--build-id` and no llama.cpp directory to measure
just a cached Q8 model. The original adjacent/English results above
predate the four extra transfer templates.

## Proposed curriculum

Neon's proposed full curriculum, in millions of valid next-token targets.
**Not trained or cleared for distribution.** Check licenses, usable
supply, duplication and benchmark overlap before adopting any source.

| Phase | Allocation | Total |
|---|---|---:|
| Learn small operations | 25 state updates, 25 verified computation traces, 30 simple English | 80 |
| Build knowledge | 260 educational web, 170 textbooks, 110 encyclopedic prose, 70 code and tests, 70 facts in several directions, 60 reading exercises from prose | 740 |
| Apply under distraction | 70 replay, 55 human reading/science QA, 55 counterfactual reading | 180 |

**First comparison:** keep 12 blocks, the current tokenizer, learning
rate, answer weights, packing, seed, 7,630 updates and existing SQuAD
training windows. Replace up to 55M of Format's 456,243,133 web targets
with diverse counterfactual reading; retain exactly 1B total. Compare
against the same number of single-world examples from independent
stories, matching task, answer lengths and position distributions, and
against original Format. Keep each example independent and shuffle
the variants apart. This distinguishes the paired evidence effect from
simply seeing more questions. Do not reduce answer weights or change the
attention mask in the same test.

The [original pilot](../scripts/contrast_pilot.py) crosses two questions
with two worlds: revised prices, rail routes through tracks, inverse
badge lookup and numeric state changes. Only prompt and answer are
training text; group, query, world and family are bookkeeping. Under the
1,024-group cap, 4,096 unique prompts were independently parsed and
solved, with changed answers for all 2,048 swaps. **Do not repeat these
four templates to fill 55M.** Expand to varied prose, competing
explanations, aliases, different relation orders and distractor lengths.
Hold out whole source articles and template families, not just instances.
Fill any shortfall with untouched Format web text and report actual counts.

Promotion screen, not a significance test: aim for at least 77/400
complete passages (+3 percentage points), more than 320/800 answers,
at least 853/2,365 ARC, and gains on unseen evidence swaps. Confirm on a
fresh article split and independent seed. Time GPU order through first
local answer, with a 300 s target and 450 s cap; report staging separately.

**Second comparison:** only if useful, test an induction prior in an
otherwise normally initialized trainable model against a norm-matched
randomized control. Keep the trained language pathway intact. Grade early
and at 1B; faster acquisition that disappears by 1B is not a quality win.

## Research behind the decision

- [What Survives the Reset](https://arxiv.org/html/2611.35333v1) tests a
  hand-built induction circuit in a 127M RoPE model. The early benefit
  faded with more training. It does not demonstrate a lasting MS-50M QA gain.
- [Exploring Weight-Space Programming](https://arxiv.org/abs/2611.09382)
  studies editing pretrained models, not from-scratch training on readable
  text. That distinction matters for Mindseed.
- [Knowledge Storage and Extraction](https://arxiv.org/abs/2309.14316)
  motivates multiple ways to retrieve a fact in controlled data.
  [From Shortcut to Induction](https://arxiv.org/abs/2512.18634) motivates
  varying evidence positions rather than letting a position solve the task.
- [BabySteps](https://aclanthology.org/2026.babylm-main.63/) is a useful
  counterexample to assuming a curriculum will automatically lift aggregate
  scores. Compare the [earlier research and data controls](reasoning.md)
  before investing in a full replacement.
