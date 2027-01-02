# Blind reasoning protocol 01

Freeze before training or drawing a test seed. This folder is outside
the published training bundle (src, scripts, pyproject.toml and uv.lock).
The evaluator had a fresh context, separate from the curriculum designer
and implementation agent, with no training material or prior scores.
SHA-256 of the evaluator's original unseen_rules.py:
`52bb5b0b96ba78ef2b41b824d6e40a1a0558786b6aa1e0990eca198e851aad9f`.

After freezing the training stream, draw one random seed. No best-of-N.
Compare Blind 01, Anchor and Boundary on all 1,000 pairs. Each member is
presented alone, with no search, retrieval, demonstrations, generation,
letters or list of options. Rank four answer texts by their summed
conditional log likelihood after the prompt minus the corresponding
sum after just `Answer:`. Use the verified MS-100M Q8 GGUF checkpoints
dequantized on Metal. Ties go to the first maximum. No prompt selection.
Check the prompts against all three training streams for any contiguous
32-token match within one training window. Report matches, do not quietly
replace or remove items.

Primary: both correct on a pair where changing one premise changes the
answer. The designer predicted at least 500/1,000. Secondary: individual
accuracy, answer changes and breakdowns by family. Independent uniform
guesses give 25% per question and 6.25% per pair **in expectation**.
A deterministic predictor ignoring the change can never get both right.
Random guessing is not a guarantee of baseline performance or a lower bound.
Stratified paired bootstrap intervals resample questions, not training
seeds or families. One training run is not evidence of reproducibility.

Give the evaluator predictions under shuffled aliases before revealing
the model mapping. Compare the frozen report with a local recomputation.
The blind claim applies to the agents and this evaluation only, not to the
coordinator, from-scratch data provenance or future reruns on this test.
The existing public probes are diagnostics, never targets for this run.

Run tests with `python -m pytest -q evaluation`. Python sources here are
under the repository Apache-2.0 license.

## Recheck the published predictions

See [the outcomes and limits](../docs/blind1b.md). To reconstruct the
test, check its digest and recompute all comparisons without checkpoints
or network access, run this from the repository root in the scoring environment:

```bash
python evaluation/compare_unseen.py data/blind1b/format-*.json
```

For a blind handoff, pass `--order` with a private permutation of
`blind`, `anchor` and `boundary`. Give only the resulting JSON as
`predictions.json` to the grader in a clean directory containing
`grade_frozen.py`, `unseen_rules.py` and `test_unseen_rules.py`.
Run `python3 -B -S grade_frozen.py` there. Rerun the comparison with the
same order plus `--check PATH/TO/report.json` before revealing the mapping.
