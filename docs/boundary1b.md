# Boundary: fewer refusal bonuses, more complete answers

[Recipe](../scripts/assemble_boundary.py) |
[Target counts and hashes](../data/boundary1b/inputs.json) |
[Scores and paired outcomes](../data/boundary1b/results.json) |
[Anchor](anchor1b.md) | [Distill500](distill500.md)

## Results

**Boundary got the best reading score of the three, but did not meet
either goal.** It needed 34 more exact answers to reach 55%. It did
better at longer answers and at choosing when to answer short questions.
It lost ground on ARC-Easy and on the two-step evidence pairs.

| Reading and transfer | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Exact /800 | 398 (49.75%) | 382 (47.75%) | 406 (50.75%) |
| Token F1 | 58.81% | 58.54% | 60.51% |
| Both correct /400 passages | 105 | 97 | 109 |
| Wrong refusals /800 | 74 | 67 | 60 |
| Correct refusals /224 unanswerable | 70 | 72 | 44 |
| One-word exact /378 | 209 | 206 | 205 |
| Two-word exact /204 | 110 | 106 | 117 |
| Three or more words exact /218 | 79 | 70 | 84 |
| ARC-Easy /2,365 | 829 | 865 | 815 |
| Number before and after edit /80 | 63 | 53 | 59 |
| Both receipt fields, familiar /512 | 60 | 30 | 60 |
| Both receipt fields, unfamiliar /512 | 24 | 9 | 2 |

We used a single training seed (42). Relative to Anchor, Boundary gained
87 exact answers and lost 63: +3 percentage points, paired 95% passage
bootstrap interval [0, 6]. Relative to Distill500, it gained 101 and lost
93: +1 point, interval [-2.375, 4.5]. These intervals capture variation
across passages, not across seeds. Neither comparison establishes a
reliable gain on new material.

| Three or more words, 218 questions | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Correct | 79 | 70 | 84 |
| Refused | 25 | 21 | 13 |
| Returned only part of a reference | 24 | 35 | 24 |
| Returned a reference plus extra words | 9 | 11 | 12 |
| Other overlap | 30 | 33 | 38 |
| No word overlap | 51 | 48 | 47 |

| Matched evidence pairs | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Short: supported exact /512 | 222 | 183 | 236 |
| Short: wrong refusal /512 | 6 | 257 | 168 |
| Short: correct refusal /512 | 19 | 439 | 384 |
| Short: answer and refusal both right /512 | 9 | 157 | 180 |
| Two-step: supported exact /256 | 157 | 144 | 138 |
| Two-step: wrong refusal /256 | 0 | 49 | 41 |
| Two-step: correct refusal /256 | 0 | 203 | 194 |
| Two-step: answer and refusal both right /256 | 0 | 112 | 97 |

## Retrieval and reasoning

| Test | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Competing second title /1,024 | 599 | 627 | 618 |
| Both questions and both orders /256 | 70 | 77 | 71 |
| Next title given first document /512 | 327 | 322 | 326 |
| Answer given both documents /512 | 286 | 302 | 302 |
| Both supporting documents found /768 | 417 | 413 | 422 |
| Both found and answer correct /768 | 237 | 253 | 245 |
| Synthetic ownership search /256 | 224 | 256 | 256 |
| Synthetic city search /256 | 93 | 160 | 168 |
| Two competing cities in one prompt /256 | 150 | 135 | 38 |

Boundary found both documents more often, but answered correctly
less often than Anchor with those sources. On the synthetic test it
could follow a search to a city, yet usually failed with two candidate
cities and two museums in the same prompt. We repeated the latter
diagnostic and reproduced every correct/incorrect bit on all three
models. Out of 256 Boundary responses, 38 matched the right city, 36
matched the distractor, **166 contained the word "museum"** after
normalization, and 16 were other errors. None were explicit refusals.
The equivalent "museum" count was 11 for Anchor and 8 for Distill500.
This is a response pattern, not proof of what caused it.

Keep Anchor as a reasoning control. To isolate the change, test the
same short-refusal reduction but leave the two-hop weights alone and
restrict the redistributed bonus to long full-paragraph answers. A
separate transfer test should ask for different answer types about
the same facts, with unseen wording and entities, before trusting a
gain on the synthetic city task.

## Runtime

One non-attested Verda FIN-03 Spot node with eight B300s. Only public
training data went to the node. Timing excludes preparing the dataset
locally and offline scoring. The verified return is an encrypted transfer
decrypted and checked on the Mac. The training interval is part of the GPU
time. No second node or fallback was used for training.

| Timing in seconds | Distill500 | Anchor | Boundary |
|---|---:|---:|---:|
| Successful CPU order to GPU order | 286.54 | 310.85 | 269.20 |
| GPU order to first observed step | 199.66 | 195.37 | 197.00 |
| Training only | 177.57 | 177.24 | 177.27 |
| GPU order to encrypted checkpoint | 380.24 | 374.11 | 376.16 |
| GPU order to verified Q8 | 418.37 | 424.74 | 421.98 |
| Successful CPU order to verified Q8 | 704.91 | 735.59 | 691.18 |

GPU delivery met 450 seconds but not 300. GPU deletion was requested
424.17 seconds after order. The instance was discontinued and all
temporary resources, including the staging CPU, disk and key, were
confirmed gone at 644.05 seconds. We left the older detached disk alone.
Order to deletion request estimates to $5.60 for GPU at $47.52/hour
and $0.007 for staging at $0.096/hour. This excludes storage and billing
adjustments. The account balance rose during the job, so it cannot
establish the itemized cost.

## What changed

Anchor was too quick to say "Not stated." when given three sentences.
It also returned only a piece of the correct long answer more often than
Distill500. Boundary changes loss weights, not the text. We did not add
documents, replace questions, move batches, change the sampling order or
fine-tune the previous model.

* In Anchor's new human, removal and FAQ pairs, 19,255 refusal labels
  carried a 32x loss multiplier. We return 16,780 to normal weight.
* For the new broken-link and missing-final-fact labels, we return
  2,368 of 4,705 emphasized refusals to normal weight. These examples
  had a smaller over-refusal problem. Numbered selection tasks and all
  prior training sections keep their original weights.
* Each removed four-token bonus goes to a previously unweighted answer
  with at least three normalized words. We emphasize its first two
  tokenizer pieces, its final content piece and its end-of-sequence
  token. The model still sees every refusal and every answer.
* The builder hashes complete framed records, retaining approximately
  1/8 and 1/2 of the respective bonuses. It chooses eligible long spans
  in digest order without consulting validation answers. Every one of
  the 38,296 records must be matched exactly once.

The 19,148 transfers move 76,592 boosted targets in each direction.
Before GPU launch we checked the pinned files for all eight ranks.
Every unmarked token and validity count matches Anchor, including the
partial final step. Both runs have 976,563 distinct windows and
3,423,665 boosted targets out of one billion. The overall loss weight
is unchanged; individual steps can differ. This is a joint test of two
weighting changes, not separate estimates of their effects.

## Evaluation

The goal is 440 exact answers out of 800 with no regression from Anchor
on ARC-Easy, grounded two-document retrieval and the synthetic two-search
tests. Report short and two-step correct refusals alongside false
refusals, supported accuracy and the number that get both halves of a
matched pair right. These tasks use supplied text or a fixed local index,
not live search. Report all results even if the interventions conflict.

For the 218 questions where every normalized answer has at least three
words, compare the normalized response against all accepted references.
Count exact matches first, then refusals, empty responses, a contiguous
piece of a reference, a response containing a reference, other word
overlap, or no overlap. A shorter span could omit the beginning or the
end; this measure cannot diagnose an early stop by itself. Re-decoding
both prior models reproduced the published 800 per-question grades for
each. The passages are reused, not a new blind test.

## Reproduction

First reproduce [Anchor](anchor1b.md#reproduction). Keep its original
uncompressed ranks and framed records under `$CACHE/anchor1b/build`.
From a clean output location run:

```bash
python scripts/assemble_boundary.py "$CACHE"
python -c 'import json, sys; a, b = map(open, sys.argv[1:]); sys.exit(json.load(a) != json.load(b))' \
  "$CACHE/boundary1b/build/inputs.json" data/boundary1b/inputs.json
```

The public-only benchmark selects `--format-trial format-boundary1b`
in `scripts/public_boot.py`. Verify the digest of the ordered rank hashes
against `PUBLIC_RANKS`. Use the [same offline scorers](anchor1b.md#reproduction)
on the verified Q8 model and the [Distill500 passage bootstrap](distill500.md#rebuild)
on the per-question results. Run `scripts/reading_lengths.py` with the
cache and results file to reproduce the exact counts by shortest reference.
For the additional error categories pass greedy predictions and the same
ordered normalized reference sets to `reading_lengths.longer_answers`.
No weights or raw passages are in this repository.
