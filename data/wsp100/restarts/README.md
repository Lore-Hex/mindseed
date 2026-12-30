# MS-100M: balanced short edits

This ablation keeps the [mixed checkpoint's](../README.md#mixed-run)
99,307,776-parameter architecture, 2B targets, seed 42, optimizer,
32x answer weight, tokenizer and kernels. It starts with random weights.
It keeps the original reading, direct WSP, command, numerical patch and
correction examples. The only replacement is the interactive stream:
32M tokens (1.6%, matching the 50M tools ratio) instead of 4,132,814.
The additional 27,867,186 targets displace FineWeb-Edu. This tests a
different amount and distribution of practice, not the effect of STOP alone.

## Data

[Download the Apache-2.0 synthetic trajectories](https://github.com/Lore-Hex/mindseed/releases/tag/ms100m-restarts-v1).
Each JSONL record holds one to four turns, each with a readable prompt
and action. The training split excludes the held-out four-term programs
and all five- and six-term programs. The generator samples a starting
depth from zero through four, then follows the teacher for up to three
additional actions. Different trajectories can share a state, especially
the all-zero observation. Deduplicating that observation would erase
almost every STOP target. The model must still decide when to stop.

The archive has 426,712 trajectories, 640,622 writes and 213,726 stops.
The [packed rank audit](windows.json) found 106,871 and 106,855 marked
stops in the two halves, each with exactly 1B targets. There were no
exact repeats among the 1,953,126 training windows after removing loss
markers. Individual examples repeat by design.

## Reproduction

Verify the downloaded archive with just Python:

```sh
python scripts/verify_edit_release.py --restarts "$DOWNLOAD"
```

To build the same training files, first follow the [mixed recipe](../README.md#reproduce).
Use its assembled directory as MIXED, the same verified TEXT reserve and a
new empty OUT. The restart mode reads the other overlays from MIXED, not
from the original external sources. No old checkpoint is an input.

```sh
python scripts/prepare_wsp100.py "$MIXED" "$SQUAD" "$SOURCES" "$DEV" "$ARC" "$OUT" --restarts "$TEXT"
python scripts/check_correction_ranks.py "$OUT" "$OUT/windows.json" --recipe format-restarts
python scripts/verify_edit_release.py --restarts "$OUT"
```

For an authorized public-only boot use `--format-trial format-restarts`.
Check the encrypted return with `recipe="format-restarts"`. Only the
training loop, including the midpoint export, is capped at 360 seconds.
Use the final local Q8 build in the same five [offline evaluations](../README.md#reproduce).
Never upload weights, account records or third-party source corpora.
