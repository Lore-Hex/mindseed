# Classroom 1B: what changes when we change the reading list?

This is a public-data experiment, not a new confidential service. Keep MS-50M's
49,297,408 parameters, initialization seed (42), 8,192-piece tokenizer,
held-out bank, 1,024-token context, AdamW schedule, Q8 export and 7,630
updates fixed. Train from random initialization. Change the data, not the
number of predictions: 7,629 batches of 131,072 targets and a masked tail.

| Source | Education | Classroom |
| --- | ---: | ---: |
| FineWeb-Edu-Dedup | 752,688,128 | 610,939,904 |
| Cosmopedia v2 | 161,290,240 | 247,463,936 |
| Cosmopedia Khan Academy subset | 0 | 22,020,096 |
| Generated arithmetic | 0 | 33,554,432 |
| Python-Edu | 86,021,632 | 86,021,632 |
| **Total** | **1,000,000,000** | **1,000,000,000** |

Classroom draws from two pinned FineWeb shards. It requires an education
score of at least 3.0, language confidence of at least 0.8 and 100 to 8,500
upstream tokens. It limits Cosmopedia v2 to textbook formats and adds
synthetic lessons from the Khan Academy subset of Cosmopedia, not original
Khan Academy transcripts. For all three prose streams, we retain the original
document-hash holdout, remove duplicate documents across streams, and exclude
documents containing a full ARC-Easy validation question after lowercasing
and normalizing whitespace. This is not a near-duplicate detector. The original
tokenizer, unchanged Python stream, and baseline are not screened by this pass.

The arithmetic generator emits equations and short problems with computed
integer answers. Operand pairs are withheld in both orders across operations.
This is a test of generalization within the generator, not proof that a number
pair never occurs elsewhere. Phrasings and elementary facts can recur. The
tiny 12-prompt smoke test is illustrative, not a clean arithmetic evaluation.

## Results at one billion targets

Classroom did better on short arithmetic and textbook passages. We did not
find convincing evidence of better general science accuracy, so Education
remains the default. Both runs used the original kernels and the same seed
on separate eight-B300 rentals. The initial losses matched on all three
held-out sources before training.

| Local Q8 evaluation | Education | Classroom |
| --- | ---: | ---: |
| ARC-Easy test | 809/2,365 (34.21%) | 822/2,365 (34.76%) |
| ARC-Easy validation | 207/567 (36.51%) | 202/567 (35.63%) |
| Held-out arithmetic | 0/100 | 13/100 |
| Greedy prefix smoke test | 3/12 | 5/12 |
| FineWeb-Edu perplexity (lower is better) | 19.94 | 20.44 |
| Cosmopedia v2 perplexity | 9.82 | 8.78 |
| Python-Edu perplexity | 4.092 | 4.099 |

The 0.55 percentage point test gain came from 177 newly correct answers
and 164 newly wrong answers (two-sided exact McNemar p = 0.52). Validation
went the other way, with 35 wins and 40 losses (p = 0.64). The test split
was not used to select training examples, but overlap with web text is
possible. Classroom solved 4 additions, 5 subtractions, 3 multiplications
and 1 division out of 25 each. That is not reliable arithmetic.

## Where the time went

With the corpus prepared locally, the public Verda Spot experiment took
**18m16s from requesting the node to verifying the encrypted return locally**.
This included the short kernel trials. The provider balance fell by $13.90
for the entire experiment. We requested deletion immediately after the
return and verified the node, disk and temporary SSH registration were gone.

| Stage | Elapsed |
| --- | ---: |
| Request to usable node | 4m49s |
| Stage and verify code and data | 1m29s |
| Short kernel trials | 7m48s |
| Full job on staged node, including export and return | 4m10s |

Subtracting the trials gives an estimated **10m29s cold**, not a measured
second launch. Only the staged run met five minutes. The training loop took
186.99s (5.35 million targets/s), versus 187.92s for Education. At the quoted
$45.568/hour, the loop alone accounts for about $2.37 of the total.

In two passes over the same 128-update prefix, median step times were
23.44 and 23.37 ms for the reference, 23.31 and 23.32 ms with vectorized
loss, and 24.51 and 24.56 ms with packed projections. The loss kernel got
faster in isolation, but the whole step improved by less than 1%. Gradient
overlap failed in the distributed worker; the launcher log did not capture
the first exception. We skipped dependent trials and kept all three
experiments off for the full comparison.

## Reproduce locally

Start with the [pinned MS-50M inputs](education.md#ms-50m-and-ms-100m-public-benchmark)
and the train and curate extras. Respect all upstream licenses. The recipes
do not grant permission to republish a corpus. Keep all downloads and model
files outside version control.

Use the [AI2 ARC snapshot](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy)
validation and test Parquet files. The scripts check their SHA-256 digests.
Only the validation question column is used for exclusion. Labels and choices
are used by the local scorer only. The test split is never used in preparation.

~~~sh
PY="$PWD/.venv/bin/python"
"$PY" -I -B scripts/prepare_classroom.py --base "$SMALL" --shards "$SHARDS" \
    --arc "$VALIDATION" --output "$CLASSROOM" --fetch
~~~

Omit --fetch to work offline with cached shards. The extra files are
fineweb-edu-1.parquet and khanacademy.parquet. Repeating the command checks
all hashes on a cache hit. It refuses incomplete directories; use a fresh
empty destination path for a new build. The original mix remains unchanged.

## Measure

The public benchmark uses the original [eight-device setup](education.md#eight-device-benchmark-experimental).
Select --classroom with --steps 128 --timings for a short trial. Compare
--vector-loss, --overlap-grad and --pack-projections separately against
the same training prefix, then repeat in reverse order. Packing computes
query, key and value together and combines the feedforward gate and up
projections. Before timing it, each rank checks loss and relative gradient
error against the unpacked decoder. Do not treat a short timing test as a
quality result. These trials discard the output.

For the full public comparison, --classroom alone uses the original kernels
and requires the operator's owner-only RAM-backed return directory. Run it
only inside the isolated public benchmark harness with encrypted return
and teardown. It is incompatible with the attested worker's --private-return
path. Never use customer data or personal deltas here.

On the owner machine with the same llama.cpp b13733 installation for both
models, set MINDSEED_LLAMA_DIR as in the README. For each verified cache ID:

~~~sh
"$PY" -I -B scripts/score_classroom.py "$ID" --base "$SMALL" --arc "$VALIDATION"
"$PY" -I -B scripts/score_classroom.py "$ID" --base "$SMALL" --arc "$TEST" --test
~~~

ARC uses all distinct four-option rows with the same question prefix and
length-normalized llama.cpp continuation scorer as the baseline. This is
not an official ARC leaderboard result. Compare the per-question bit strings
only for the same split, ordering and runtime. The paired test measures
question-level variation, not variation across training seeds. The other
checks use greedy decoding, not the interactive anti-repetition setting.
Perplexity uses dequantized Q8 tensors on the same 8,192 targets per source.
