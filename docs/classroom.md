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
