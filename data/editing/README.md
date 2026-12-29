# MS-50M editing data, version 1

[Download seven JSONL archives](https://github.com/Lore-Hex/mindseed/releases/tag/ms50m-edit-data-v1) ·
[Checksums](manifests/synthetic.json) · [Results](../../docs/edit-controller.md) ·
[Independent review and new test](../../docs/edit-review.md)

MS-50M learned when to call a numerical solver on familiar inputs.
It did not improve on the scripted solver. This release includes the
unsuccessful comparisons as well as the 768/768 network repairs.

## Download and check

From a checkout of the release tag, with GitHub CLI and Python 3.12+:

```sh
gh release download ms50m-edit-data-v1 --repo Lore-Hex/mindseed --dir .local/edit-v1
python scripts/verify_edit_release.py .local/edit-v1
```

The verifier uses the manifest **in the checkout**, not a checksum supplied
by the downloaded directory. It checks compressed sizes and SHA-256,
decompresses every file and counts JSON objects. No GPU, model or Python
dependencies needed. To inspect the first command with a standard shell:

```sh
gzip -dc .local/edit-v1/commands.jsonl.gz | head -n 1
```

## What's in the files

UTF-8, one JSON object per line, gzip compressed. Each selected stream retains
its order before packing and includes repeats. A row is not necessarily a
single prompt, a distinct example, or a token. **926,133 selected rows across
variants**, not one training set; another 20,449 are an overlapping reference
view. Do not concatenate these files to reproduce a 1B run.

| File (.jsonl.gz) | Rows | Record and role |
|---|---:|---|
| constructions | 7,010 | `truth_table`: 16 T/F values in binary input order. Rebuild answers with [construct](../../scripts/prepare_wsp_mix.py). |
| trajectories | 85,986 | `turns`: ordered prompt/answer pairs for single actions and longer repair sequences. |
| repairs | 45,653 | `prompt`, `answer` and optional `check` for synthetic repairs. |
| restarts | 213,386 | `turns`: short repair sequences, 427,180 prompts. |
| readout | 174,538 | `prompt` and `answer`: choose signed columns directly. |
| commands | 399,560 | `prompt` and `answer`: abstract state and next tool. 373,946 distinct records. |
| transitions | 20,449 | Reference teacher: `probe_residual`, `mixed_coefficients`, `tool`, `args`, `next_residual`. Not extra training material. |

[Format WSP](../../docs/wsp50.md) used the first two streams alongside
externally sourced examples. [Format Editor](../../docs/editor-trial.md)
and [Format Tools](../../docs/edit-controller.md) both kept that earlier
50M-target substitution and added another 50M: repairs (16M), restarts
(16M) and **either** readout **or** commands (18M). Each kept 900M Format
targets, for 1,000,000,000 total. The generator counted 7,290 candidate
truth tables; the exact budget fitter retained 7,010.

## Evidence in Git

- [runs](runs): eleven public-data GPU trial records and a separate local
  fine-tuning receipt. Use [Format trials](../../docs/format-trials.md)
  for protocols, cold timing boundaries, costs and seed limitations.
  The tools run was **not** confidential computing.
- [scores](scores): saved benchmark outputs, including Q8, history,
  WeightBench, [unseen networks](../../docs/edit-transfer.md) and OpenWSP
  v8 public practice. `ctrl-` files use the controller; `edit-` files are
  comparison runs. The new [boundary test](scores/boundary-policy.json)
  records every prediction, including invalid choices. No generated
  command was executed in that test.
- [manifests](manifests): rank hashes, preparation counters and archive
  checksums. The `format-wsp/mix.json` entry describes the inherited
  Education base, not the final overlay. Rank manifests correspond to
  the pins in [bench_8gpu.py](../../scripts/bench_8gpu.py).

## Rebuild or rescore

Use the training and curation extras, pyahocorasick and the input versions
in [WSP](../../docs/wsp50.md#reproduce), [Editor](../../docs/editor-trial.md#reproduction)
and [Tools](../../docs/edit-controller.md#reproduction). `RANKS` contains
`format-wsp`, `format-editor` and `format-tools`, including the tokenizer.
`TRAIN` and `TEST` are the original WSP dataset directories. Use new output paths.

```sh
python scripts/export_edit_data.py "$RANKS" "$BOOKS" "$QA" "$TRAIN" "$TEST" "$DEV" "$ARC" "$OUT"
python scripts/audit_edit_policy.py "$BUILD" --tokenizer "$tok" \
  --commands "$OUT/commands.jsonl.gz" --report "$REPORT"
```

The exporter replays selection and checks each 50M-target substitution
against the eight pinned ranks for its variant before publishing locally.
Compressed hashes are for the uploaded bytes; zlib versions can differ.
The policy test requires a locally compiled Format Tools Q8 build and
the current controller's Apple MPS runtime.

Original synthetic records: [Apache-2.0](../../LICENSE), see [NOTICE](../../NOTICE).
Third-party corpora, task text and tokenized mixed training shards are
not redistributed. Obtain those inputs separately under their own terms.
No trained model weights, private cache, credentials or cloud resource
identifiers are included.
