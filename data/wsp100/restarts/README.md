# MS-100M: balanced short edits

**Interactive editing recovered. General weight editing did not.** On the
same stateless probe tests the model stopped correctly on every write and
all but one repair, without any host override. That last repair reached
the target but failed to stop. Neither model generalizes well on the
larger WSP split. These are single-seed comparisons, not a size sweep.

| Final Q8 checkpoint | 50M tools, 1B | 100M mixed, 2B | 100M restarts, 2B |
|---|---:|---:|---:|
| [Interactive writes](direct.json) /512 | 512 | 0 | 512 |
| Interactive repairs /512 | 505 | 0 | 511 |
| Direct WSP /600 | 79 | 101 | 101 |
| Larger WSP /600 | 29 | 31 | 25 |
| [Tool decisions](policy.json) /1,019 | 1,019 | 1,019 | 1,019 |
| Solver-assisted repairs /768 | 768 | 768 | 768 |
| [Qwen public practice, exact](qwen.json) /24 | 11 | 11 | 11 |
| [SmolLM2 transfer, exact](smol.json) /24 | 4 | 4 | 4 |
| [Exact reading answers](language.json) /800 | 301 | 381 | 377 |
| Both answers correct /400 passages | 57 | 93 | 93 |
| ARC-Easy /2,365 | 841 | 933 | 925 |

Against mixed 100M, 30 passages improved and 30 regressed. ARC-Easy
gained 157 questions and lost 165 (paired two-sided McNemar p=0.697).
Hidden and output repairs on direct WSP rose from 9 to 18/200, but
detection fell from 62 to 51/100. No construction tasks were solved.
The assisted repairs still depended on a numerical solver and just 12
distinct controller states. Qwen and SmolLM2 each kept the same 11/12
unrelated answers. The public practice set is not an official leaderboard.

The disposable record test improved from 440 to 543/1,024 exact on held-out
synthetic wording. The handwritten test still had only 4/16 correct changes,
with 4 unintended writes on 16 ambiguous requests. Do not use this model
for autonomous edits to real records.

## Runtime

One public, non-attested FIN-03 Spot node, eight B300s. The [run record](run.json)
shows 352.92 seconds training including the midpoint export, down just
0.31 seconds. The GPU order to first local output took 583.80 seconds.
CPU order to GPU order fell from 334.34 to 271.08 seconds with one SSH
transport per partition instead of a shared connection. Network conditions
were not controlled. Total to first output was **854.88 seconds** versus
934.93, excluding corpus assembly and offline evaluation. That first
output did not correctly name the capital of France.

The balance decreased **$7.8294** between the first preflight and confirmed
cleanup, not an itemized bill. At $48/h, training alone represents $4.71
of the $7.81 GPU order-to-deletion-request cost. CPU staging adds $0.007
at $0.096/h. Both instances, the temporary disk and the key were removed.

## Setup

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
