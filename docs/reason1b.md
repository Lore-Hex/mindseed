# Reason: can a quarter-billion targets teach premise sensitivity?

[Curriculum manifest](../data/reason1b/inputs.json) |
[Rank audit](../data/reason1b/audit.json) |
[Training code](../scripts/assemble_reason.py) |
[Independent exam](../evaluation/transfer03.py)

**Do not replace the baseline.** A quarter-billion targets made MS-100M
much better at familiar exercises, not at applying the rules to unfamiliar
ones. It solved both sides of 2/400 new pairs. It scored below the
published GPT-3 Small reference on all seven tasks. This is one training
seed. The extra exercises also displaced other material.

[Training and item grades](../data/reason1b/results.json) |
[New pairs](../data/reason1b/transfer.json) |
[Old pairs](../data/reason1b/repeat.json) |
[Prompt variant](../data/reason1b/labeled.json) |
[Practice questions](../data/reason1b/format.json)

## Does it follow a changed fact?

On each independent pair, a one-word edit changes the correct answer.
We asked the two versions separately, with four possible answers each.
The controls use archived checkpoints, not fresh training runs.

| Model | New: individual /800 | New: both /400 | New: answer changed /400 | Previous: both /400 |
|---|---:|---:|---:|---:|
| Anchor | 193 | 1 | 20 | 0 |
| Boundary | 204 | 1 | 21 | 4 |
| Focus | 189 | 0 | 12 | 1 |
| Reason | 192 | 2 | 14 | 2 |

Reason gave the same answer on **386 of 400** new pairs. Its two
successes were one kit and one ride problem. The 0.5 percentage point
gain over Focus has a paired, family-stratified 95% bootstrap interval
of 0 to 1.25 points. This describes item variation, not seed variation.
Uniform independent guesses would average 25% on single questions and
6.25% on whole pairs. Model errors on nearly identical inputs are highly
correlated, unlike those guesses. A separate evaluator checked the
anonymized predictions against the keys, including each family.

After seeing the results, we added a paragraph break and a **Question:**
label to the same final questions. Reason got 182/800 and 5/400 pairs;
Focus got 192/800 and 1/400. This is a prompt check, not a second
independent sample.

**Did the scores move in the right direction even without changing the
winner?** We re-scored the original prompts, reproducing every top choice.
For a pair whose correct answers are i and j, take the log probability
of i relative to j before the edit, minus that same quantity after the
edit. Fixed preferences for either answer cancel out. A positive margin
means a shift in the desired direction. The model never sees the answer
keys. This [post-hoc diagnostic](../data/reason1b/signal.json) uses the
two known answers to grade direction, not to make a new prediction.

Reason moved in the right direction on 188/400 pairs, versus 187 for
Anchor, 194 for Boundary and 207 for Focus. No ties. Even this weaker
test does not show reliable transfer for Reason. These small differences
on four families do not establish a ranking of the curricula.

## Learning the exercise format

On new instances of the **training** generators, Reason produced the
correct short answer through the period on 817/1,600 questions (51.1%),
both questions on 234/800 passages. Focus scored zero on both. Scores
ranged from 163/200 on conditional networks to 32/200 on experiments.
That is a format-specific skill. The independent test also differs in
task and scoring method, so the difference between scores is not a
controlled measure of overfitting.

Dropping the final period from the required token prefix gave Reason
749/1,600 (190 pairs) and Focus 61/1,600 (zero pairs). This is not a
strict relaxation: 164 target strings with numeric endings tokenize
differently without punctuation. Neither diagnostic requires the model
to stop after the answer.

In the replaced slots we counted complete, nonoverlapping 16-token
blocks starting after each lesson's BOS, ignoring the last partial
block. Before: 11,170 repeat occurrences after the first out of
15,323,792 (0.073%). After: 3,974,305 out of 15,159,619 (26.22%).
Distinct training windows did not imply diverse wording. This metric
is alignment-sensitive, not a count of duplicated documents. Final-step
loss fell from 2.23 to 1.89, but loss on held-out FineWeb-Edu,
Cosmopedia and Python rose from 3.17/2.53/3.38 to 3.26/2.65/3.44.

## Reading and reasoning

| Diagnostic | Anchor | Boundary | Focus | Reason |
|---|---:|---:|---:|---:|
| Exact answers /800 | 382 | 406 | 381 | 335 |
| Both questions /400 | 97 | 109 | 96 | 81 |
| Correct abstentions /224 | 72 | 44 | 53 | 64 |
| False abstentions /800 | 67 | 60 | 67 | 70 |
| Both number edits /80 | 53 | 59 | 58 | 55 |

Reason got 63/204 on FOLIO, 145/250 on navigation and 86/250 on
shuffled objects. For Web of Lies and the reversed initial premise
it scored 130/250 and 120/250. Both were right on 14 pairs (Focus: 1),
but both were wrong on 14 as well. Total accuracy was 250/500
versus 251/500 for Focus.

## GPT-3 Small reference

Full accuracy in percent. These are local approximations of the
[zero-shot results in Table H.1](https://arxiv.org/pdf/2005.14165#page=63),
not identical implementations. See [protocol and splits](seven.md).
The last column removes the union of flagged examples across all four
MS-100M models. There is no equivalent filtered GPT-3 result.

| Task | N | Anchor | Boundary | Focus | Reason | GPT-3 Small | Reason screened |
|---|---:|---:|---:|---:|---:|---:|---:|
| arc-easy | 2376 | 38.22 | 36.32 | 38.43 | 35.52 | 43.6 | 844/2376 |
| openbookqa | 500 | 31.60 | 31.60 | 32.80 | 30.20 | 35.6 | 141/471 |
| piqa | 1838 | 58.60 | 57.40 | 56.69 | 55.98 | 64.6 | 897/1607 |
| lambada | 5153 | 18.28 | 18.13 | 19.12 | 19.12 | 42.7 | 985/5153 |
| hellaswag | 10042 | 28.25 | 28.12 | 28.23 | 27.95 | 33.7 | 2807/10042 |
| race-m | 1436 | 39.14 | 38.72 | 37.26 | 37.81 | 42.1 | 543/1431 |
| race-h | 3498 | 30.76 | 30.79 | 30.39 | 29.87 | 35.2 | 1041/3484 |

On RACE-M the article without the question got 525/1,436; restoring
the question gained 73 answers and lost 55. The question without the
article got 392. The 2,365-item ARC check in the reading receipt is a
different scoring protocol from the 2,376-item historical comparison.
All 110 individually rescored CPU checks agreed with the Mac Metal
grades. The [overlap screen](../data/reason1b/overlap.json) added no
flags relative to Focus. It still flagged short matches and four RACE-H
items sharing an article (indices 581 through 584).

## Time and cost

One public-data, non-attested Verda Spot 8x B300 run in FIN-03,
99,307,776 parameters from scratch, seed 42, 1B targets. The verified
Q8_0 model stayed local. No further GPU runs for scoring.

| Stage | Time from GPU request |
|---|---:|
| Instance running | 0:42 |
| Guest ready | 2:32 |
| First update observed | 3:11 |
| Last update observed | 6:05 |
| Encrypted model ready | 6:10 |
| Verified on Mac | **6:32** |
| Deletion requested | 6:33 |
| Cleanup confirmed | 8:41 |

Training alone took **177.29 seconds**, 5.64M targets/s. The five-minute
end-to-end target was missed by 92 seconds even with a preloaded disk.
Starting from the temporary CPU staging request, return took **9:34**.
This excludes corpus construction and evaluation. Verda credit decreased
**$5.20** after settlement (GPU $47.52/h, CPU $0.096/h). Both instances,
the trial disk and the temporary SSH key were removed. No private
training data was used.

**Next comparison:** retain the broad reading mix and vary the wording
and document structure of a smaller set of exercises. Screen repeated
phrases before training, not just whole windows. Freeze the next
independent test before inspecting outputs.

## What changed

The [Focus](focus1b.md) model rarely changed its answer when a decisive
fact changed. In this test we replace complete tutorials and FAQs with
**781,060** multi-question lessons. No fine-tuning, teacher API calls,
retrieval at inference, benchmark questions as positive examples or
additional training steps. The intervention changes both the subject
matter and the structure of the lessons. It cannot isolate the effect
of any single part.

| New training material | Lessons | Token targets |
|---|---:|---:|
| Multiple questions with different evidence sentences | 17,183 | 7,793,372 |
| Two encyclopedia excerpts, assignment rules and a what-if | 260,115 | 122,206,762 |
| Deliveries | 32,817 | 8,151,100 |
| Controlled experiments | 65,352 | 16,364,524 |
| Directions | 65,351 | 15,052,858 |
| Conditional networks | 66,644 | 17,207,840 |
| Reported speech | 69,710 | 14,398,218 |
| Timetables | 70,520 | 19,548,202 |
| Ticket rules | 66,255 | 14,602,577 |
| Ordering | 67,113 | 14,674,677 |
| **Replaced** | **781,060** | **250,000,130** |
| Unchanged outside the replacement slots | | 749,999,870 |
| **Total** | | **1,000,000,000** |

1. [Grounded questions](../scripts/reason_sources.py) use existing
   synQA and AdversarialQA training questions, not new source corpora.
   Answers must match literal spans at the supplied offsets. A paragraph
   has two to four questions, with different unique support sentences.
   The answer and its evidence are both part of pretraining. Some
   individual questions and passages may already occur in the parent.
   Literal agreement does not prove that every label is semantically correct.
2. Cross-document questions use two previously unselected Wikipedia
   paragraphs, preferring shared topics. A unique clue identifies a
   passage, which determines an assigned reader. A follow-up either
   changes that assignment or makes an irrelevant change. A separate
   question asks for a missing word in a quotation from the other entry.
   Names and assignments are fictional; the source text is not rewritten.
   This is a deliberately restricted form of reasoning, not general QA.
3. A separate author without access to the benchmarks wrote the
   [scenario generator](../scripts/reason_lessons.py). Each scenario
   includes three questions and a counterfactual, with short explanations.
   [Solvers](../tests/test_reason_lessons.py) check answers from the
   rendered text. During selection we rejected 41,658 exercises asking
   who should sign for loading. A route assignment is insufficient
   evidence for a signature responsibility. Many different parameter
   combinations still share a small number of templates.
4. The packer uses the pinned [Focus](focus1b.md) ranks. It fits one
   to three complete lessons into each of 506,580 unweighted slots.
   It never truncates, pads or moves adjacent examples. The uncompressed
   SHA-256 pins apply even when a rank is stored compressed.
   An independent pass reconstructed the actual replacements: 247,665,507
   token IDs changed. The difference from 250,000,130 includes matching
   boundary tokens. The other inputs, per-step counts, all 3,423,665
   boosted targets, and 976,563 distinct nonempty windows were preserved.

These are supervised examples inside a from-scratch next-token run,
not a claim that unrestricted prose has equivalent information density.
The code is Apache-2.0. See [source pins](../data/anchor1b/sources.json)
and [Anchor](anchor1b.md) for the datasets and upstream terms.
No unrestricted rights to republish third-party text are implied.
No training texts or weights are included in the results.

## What was held out

The generator, verifier and curriculum were fixed in
[91e43d5](https://github.com/Lore-Hex/mindseed/commit/91e43d53385241730ea64bfccc6077e327b120a2)
before launch. A separate evaluator without the training code or previous
results generated the fresh test. The generators were designed separately,
not selected to guarantee unrelated subject matter. Both include transit
problems, for example. The test measures transfer to **new questions and
rules**, not necessarily entirely new domains.

* Primary: 400 fresh pairs, seed 851973062741, four balanced families.
  One premise word changes, the question is fixed, and the correct
  answer must change. Rank four answer texts, subtracting their generic
  answer log likelihoods. Score the whole pair. All 800 answer keys
  were also solved from the English independently of the choices.
  Ordered records SHA-256:
  `0f64d1a66b87671aab68005fa32e8bc32e8b17d7d643fcb76473677384c1ae06`.
* Repeat: the 400 earlier [Focus](focus1b.md#fresh-reasoning-test)
  pairs. Re-scoring the controls reproduced every choice. This test
  was known before training. It is not independent evidence.
* Diagnostic added during provisioning: 100 new scenarios per training
  family from seeds starting at 2,000,000, beyond the 1,100,000 candidate
  limit. Ask the first two questions separately, with no earlier answers
  in the prompt. Require distinct answers. Match the greedy short answer
  through its final period. After seeing Focus score zero on that rule,
  also check the correct token prefix without the period. That second
  test permits extra generated text, so it is not exact answer accuracy.
  Both checks use the training generator and are **not** blind transfer.
* Apply the [same public evaluation](seven.md) and reading checks as the
  parent. Exclude held-out text during curation. Report scores both
  before and after removing the union of flagged items across models.
  The screens cannot rule out paraphrases or shared source material.

## Reproduce

Start from [Focus](focus1b.md#rebuild) including the Anchor source
files, unused screened Wiki paragraphs and the local Focus exchange
ledger. Use the same tokenization and pinned evaluation sources.
Install the previous curation dependencies, including pyahocorasick.
All commands below run locally. The three candidate pools are
independent. They include data under the upstream licences; do not
check them in.

```bash
python scripts/assemble_reason.py qa "$CACHE"
python scripts/assemble_reason.py wiki "$CACHE"
python scripts/assemble_reason.py rules "$CACHE"
python scripts/assemble_reason.py build "$CACHE"
python scripts/assemble_reason.py audit "$CACHE"
RANKS="$CACHE/reason1b/build/format-reason1b"
DATA="$CACHE/science-transfer"
python scripts/science_overlap.py "$DATA" "$RANKS" "$CACHE/reason1b/seven.json" --seven
python scripts/science_overlap.py "$DATA" "$RANKS" "$CACHE/reason1b/reasoning.json" --reasoning
```

Use the public research runner's `--format-trial format-reason1b`
with these pinned ranks. Neither the hosted worker nor a ticket is
part of this benchmark. The score commands require receipts and the
corresponding local builds. Set `OUT` to a new directory.

```bash
mkdir "$OUT"
REASON="$CACHE/reason1b/format-reason1b-blocks/format-reason1b.json"
FOCUS="$CACHE/focus1b/format-focus1b-blocks/format-focus1b.json"
ANCHOR="$CACHE/anchor1b/format-anchor1b-blocks/format-anchor1b.json"
BOUNDARY="$CACHE/boundary1b/format-boundary1b-blocks/format-boundary1b.json"
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/transfer" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial transfer --device mps
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/signal" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial transfer --device mps --assignment-margins
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/repeat" "$REASON" "$FOCUS" "$ANCHOR" "$BOUNDARY" --trial repeat --device mps
python evaluation/score_focus_pairs.py "$CACHE" "$OUT/labeled" "$REASON" "$FOCUS" --trial labeled --device mps
python evaluation/score_reason_format.py "$CACHE" "$OUT/format.json" "$FOCUS" "$REASON" --device mps
python evaluation/score_reason_format.py "$CACHE" "$OUT/prefix.json" "$FOCUS" "$REASON" --device mps --content-only
python scripts/score_reading_billion.py "$REASON" "$CACHE" "$CACHE/arc-easy-4160597d.parquet" "$OUT/reading.json"
python scripts/score_seven.py score "$DATA" "$OUT/results" "$REASON" --device mps --tasks arc-easy openbookqa piqa lambada hellaswag race-m race-h folio navigate objects lies lies-flipped
python scripts/score_seven.py score "$DATA" "$OUT/results" "$REASON" --device mps --tasks race-m --omit question
python scripts/score_seven.py score "$DATA" "$OUT/results" "$REASON" --device mps --tasks race-m --omit article
python scripts/report_focus.py "$DATA" "$OUT/results" "$REASON" "$OUT/scores.json" --trial reason
```
