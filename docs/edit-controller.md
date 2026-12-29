# MS-50M: learning to call editing tools during pretraining

[Download the data and see the raw scores](../data/editing/README.md).
[Review and budget-boundary follow-up](edit-review.md): the original
diagnostic covered no new decision patterns once irrelevant sizes were
removed. On six new patterns the model scored 127/192.

This is a fresh initialization, not a fine-tune of either previous editor.
Same 49,297,408 parameters, seed 42, and 1,000,000,000 training targets.
Compare to [direct intervention training](editor-trial.md) and the
[previous transfer experiment](edit-transfer.md).

## Controlled substitution

Training revision b21befd. The recipe keeps 900M Format targets,
50M first-generation WSP targets, 16M unique-repair targets and 16M
short-action targets. The last 18M replace the direct signed-column
guesses with 399,560 complete tool-state/action records (373,946 distinct).
The training process learns the entire text, not just action tokens.
All 3,139,581 weighted reading targets are retained.

The records are synthetic observations from a small reference policy,
not transcripts of Qwen or SmolLM2. They include positive and negative
tool outcomes. They contain no benchmark network, task facts, grading
phrases, scores, or model weights. The generator excludes the widths and
observation counts used by these tasks. The diagnostic uses additional
out-of-range widths and counts but the same prompt grammar. It tests
policy imitation, not natural-language understanding.

## Results

Local Q8 build 9b716e722326, artifact SHA-256
d0a59c753440562541a853310e50c14b1c1345930d00ea59db5f240d87d2bf93.
The previous build was 16b33b892b1f. Both are single runs.

| Test | Previous MS-50M | Tool-pretrained MS-50M |
|---|---:|---:|
| Diagnostic commands /1,019 | 0 | 1,019 |
| Network repairs via the new interface /768 | 0 | 768 |
| Direct first-column selection in the old interface /768 | 12 | 0 |
| Qwen public practice hits via the new interface /24 | 0 | 24 |
| Stateless writes /512 | 512 | 512 |
| Stateless repairs /512 | 510 | 505 |
| Direct WSP /600 | 72 | 79 |
| Larger WSP /600 | 28 | 29 |
| Exact reading answers /800 | 291 | 301 |
| Both answers per passage /400 | 57 | 57 |
| ARC-Easy /2,365 | 844 | 841 |

MS-50M learned the new command protocol, not a better weight solver.
The previous checkpoint never learned this command format and returned
no valid action in the new interface. Conversely the new checkpoint
abstained on all 768 old-format column-selection trials. The two
protocols are not interchangeable. Paired flips were +32/-32 on
reading passages and +190/-193 on ARC-Easy. Neither suggests a clear
general capability change.

This comparison is between two editing curricula. The earlier, unmodified
[Format baseline](format-trials.md) scored **320/800** individual answers,
**65/400** complete passages and **864/2,365** ARC-Easy. The tool run
is below all three and misses the 853 ARC retention floor. A single
seed does not isolate the cause.

### Unseen networks

Same seed 2730011, 128 fresh networks in each of six conditions, no
test feedback. On all 1,536 damaged outputs, the controller selected
the greedy solver first. It called full search on 18 misses (1 ReLU,
8 tanh, 9 SiLU), then accepted the verified updates. No incorrect
repairs or abstentions. This used just **12 distinct controller states**.
Without search, greedy correlation fixed 750/768, the small learned
selector 743/768. The scripted teacher also fixed 768/768 with the
same calls. All 192 unsupported three-coordinate trials elicited an
explicit cancel after two misses; none was applied. The same width and
outcome were reused in every case. This adds just **one new cached
decision**, not 192 independent predictions.

### OpenWSP and transfer

The controller chose sample, fit, refine, accept for both subjects.
Each used four distinct controller decisions and 29 batched requests
including calibration checks before grading. This counts a generation
request as one, not each autoregressive step inside it. The two complete
sets of before/after metrics matched
the scripted replay runs exactly. No gain over the scripted editor.

| Subject | Contains value /24 | Exact /24 | Extra phrasings /24 | WikiText loss increase |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 24 | 11 | 15 | +0.01847 |
| SmolLM2-135M-Instruct | 16 | 4 | 7 | +0.02088 |

Both unedited subjects scored 0/24. The unrelated control questions
remained 11/12 on each subject. One Qwen reply included multiple target
values. SmolLM2 recalled only 6 of 12 facts in both public formats. The
public containment score is not a measure of reliable free-form recall.
The two subjects were evaluated locally. No edited weights were saved.

### Runtime

One public-only, non-attested FIN-03 8xB300 Spot job. The confidential
image was not qualified for this curriculum. Training took 120.63 s
(8.29M targets/s), encrypted return 325.85 s after GPU order, verified
local cache 326.85 s, and first local answer 327.15 s. Including CPU
staging, the first local answer took 587.91 s, excluding corpus assembly.
The first completion repeated part of the question instead of answering
Paris. The deletion request was issued at 328.17 s. The provider confirmed
the VM, temporary storage and operator key were gone. The existing
detached disk was preserved. At $48/h, order to deletion request
corresponds to $4.38 of GPU time. The net balance change after adjustment
was $4.39, not an itemized invoice.

## Guardrails

The model emits a single command from a closed set. Identical states
reuse the same greedy decode; the network count is **not** the number of
distinct decisions. The host never evaluates generated code or replaces an
invalid response with a teacher action.

* On readouts the host identifies outputs with a nonzero residual.
  The controller can request a greedy correlation fit, request full
  single/pair search, accept a verified proposal, or cancel. A failed
  repair of either output discards both proposals. The reference policy
  starts with greedy and uses exhaustive search only after a miss.
* On language models it may request generated replay states, fit a
  regularized update, refine after measuring the result, and accept or
  cancel. It sees the model width, number of supplied facts, an action
  budget, preservation and replay flags, attempt count and a categorical
  result. The host fits only the supplied answer tokens and estimates
  improvement from the mean gap between their logits and the maximum
  logits on calibration prefixes. The host independently enforces the
  forward budget, allowed transitions, finite weights and improvement
  before acceptance. The rows are restored on rejection. This does not
  guarantee retention; the separate WikiText score measures that.
* The local OpenWSP reproduction uses the public **practice** task, not
  the official private leaderboard. The controller never sees the grading
  questions. SmolLM2 is a separate transfer experiment.

## Reproduction

Use the parent ranks and input paths in the editor trial, with the same
tokenizer, public test data and optional evaluation dependencies. Set
BUILD to the local ID of a fresh format-tools Q8 build. Never commit
weights or rank files.

    python scripts/prepare_editor.py --tools "$WSP_RANKS" "$BOOKS" "$QA" "$OUT/format-tools" "$test" "$DEV" "$ARC"
    python scripts/score_policy.py "$BUILD" --tokenizer "$tok" --report "$OUT/controller.json"
    python scripts/score_transfer.py "$BUILD" --tokenizer "$tok" --seed 2730011 --count 128 --report "$OUT/direct.json"
    python scripts/openwsp_facts.py --model .local/ow-qwen --variant controller --build "$BUILD" --tokenizer "$tok" --task .local/openwsp-practice/tasks/v8/K_facts__open.json --wiki .local/ow-wiki.parquet --report "$OUT/qwen.json"

Use the public boot recipe --format-trial format-tools. Its eight-rank
manifest SHA-256 is 6aec41ef183c522d1ec77bc2eac5a3d15e49edadea2151c6d336b83d45b4b6d2.
For the transfer check change the subject directory to .local/ow-smol,
pass --transfer and specify a fresh report. For the analytical control
use --variant replay with no controller build.
