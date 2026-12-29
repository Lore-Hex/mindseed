# What did MS-50M learn to edit?

**Keep the numerical editing tools. Don't spend another billion tokens
teaching a language model to choose between them from a fixed menu.**
In these tests the model matched a few lines of Python, never beat them,
and failed when the budget was too small to start. A more useful job for
the language model is understanding what a person wants corrected.

This is a synthesis of Neon’s independent review of the code and experiment
notes at `a4f647d` and a subsequent local test of the frozen MS-50M Q8 build
`9b716e722326`. Neon did not train or score the model. The new test below
was motivated by the review, not part of the original evaluation.
[Experiment](edit-controller.md) · [Data and run records](../data/editing/README.md)

## A harder test of tool selection

The [teacher](../scripts/edit_policy.py) ignores width and only distinguishes
zero from nonzero observation counts. We removed width and replaced positive
counts with a single marker, retaining all other text. The 399,560 training
records and 1,019 diagnostic prompts each reduced to **114 distinct patterns**.
All 114 diagnostic patterns occurred in training. This explains why 1,019/1,019
was weak evidence of generalization even though the sizes were held out.

We then tested six previously absent patterns at 32 width/count pairs each.
These are six decisions with repeated variations, not 192 independent tasks.
The [raw predictions](../data/editing/scores/boundary-policy.json) came
from the model alone. No predicted command was executed.

| Situation | Teacher | Prediction | Correct |
|---|---|---|---:|
| Replay required, 1 action left | cancel | sample | 0/32 |
| Replay required, 2 left | cancel | sample | 0/32 |
| Already improved, none left | accept | 31 accept, 1 refine | 31/32 |
| No protection needed, none left | cancel | cancel | 32/32 |
| Replay ready, none left | cancel | cancel | 32/32 |
| Retry after a miss, none left | cancel | cancel | 32/32 |

**127/192 (66.1%)**. On all 64 insufficient positive budgets the model
asked for replay instead of cancelling. This is a limitation of the learned
policy, not evidence of an actual budget overrun. Keep budgets, validation
and rollback under independent host control. Treat these six cases as
regression tests from here on, not a fresh benchmark.

## Separate the solver from the controller

- **Unseen networks.** Greedy alone fixed 750/768. Exhaustive search after
  a miss brought both Python and MS-50M to 768/768. Across all those networks
  there were just 12 different controller inputs. The 192 unsupported trials
  added one more cached decision. The repair technique transferred; this
  does not show the controller can invent repairs. The old signed-column
  interface is a different task; its zero score is not a clean test of
  arithmetic ability. [Network protocol](edit-transfer.md)
- **OpenWSP v8, public practice only.** Four decisions per subject reproduced
  the scripted editor. Counting exact answers instead of substring hits
  changes Qwen from 24/24 to 11/24 and SmolLM2 from 16/24 to 4/24. On extra
  phrasings the exact scores were **6/24 and 1/24**. Unrelated controls stayed
  at 11/12 on each. A small average WikiText loss increase cannot rule out
  damage on questions involving the particular tokens whose rows changed.
  [Qwen](../data/editing/scores/ctrl-qwen-9b716e722326.json) ·
  [SmolLM2](../data/editing/scores/ctrl-smol-9b716e722326.json)
- **General ability.** Compared with unmodified Format, complete reading
  passages fell from 65 to 57 out of 400 and ARC-Easy from 864 to 841 out of
  2,365. The latter misses the 853 retention floor. This is one training
  seed, not evidence of a causal effect. [Baseline](format-trials.md)

## Before the next comparison

The [fact harness](../scripts/openwsp_facts.py) compares the refined result
against the initial loss, not the best intermediate result. A worse second
step could therefore be accepted. This is a code risk, not an observed loss
in the archived trials. Save the best verified candidate and test rollback.
Report remaining action slots separately from the actual compute budget:
29 batched requests are not 29 token steps. The controller also
[selects MPS directly](../scripts/edit_policy.py), independently of the
subject device. Record both devices and count uncached calls explicitly.

## Proposed experiments, not results

1. **Test the editor locally first.** Freeze new phrasings and unrelated
   controls that use each edited token both as input and as target. Compare
   the current tied-row edit, an internal projection edit and retrieval from
   a local reference index. Require at least 75% exact on Qwen and 50% on
   SmolLM2, at most one additional broken control, and loss increases no
   greater than 0.02 nats overall and 0.10 on affected tokens. If editing
   fails, keep mutable facts in the reference index.
2. **Separate speed from quality.** Training was 120.63 s of the 327.15 s
   from GPU order to local answer. Remove at least 28 s from the other
   206.52 s before another speed claim. Include CPU staging separately
   (587.91 s total here). Compare Format and induction with matched seeds,
   three cold starts each, and separate public from attested results.
3. **Give the model a language problem.** Parse messy corrections into
   entity, relation, old value, new value or abstention. Hold out entire
   entities and wording families, including contradictory notes. Start with
   rules and local retrieval. Only consider another mixed pretraining run
   if a small pilot can beat that baseline by 20 percentage points, reach
   80% exact extraction and 90% correct abstention. For a 1B run, try at most
   15M replacement targets and preserve at least 853 ARC answers and 65
   complete passages. Let deterministic tools apply and verify the proposal.
