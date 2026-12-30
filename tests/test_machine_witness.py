# SPDX-License-Identifier: Apache-2.0
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from machine_witness import canonical_minimal, witness


def test_canonical_minimal_ignores_state_names_not_observable_behavior():
    counter = [[[0, 1], [0, 2], [1, 0]] for _ in range(4)]
    renamed = [[[0, 2], [1, 0], [0, 1]] for _ in range(4)]
    key = canonical_minimal(counter)
    assert key is not None and key == canonical_minimal(renamed)
    assert canonical_minimal([[[0, 0], [1, 1]]] * 4) is None  # unreachable
    assert canonical_minimal([[[0, 1], [0, 0]]] * 4) is None  # equivalent
    renamed[0][2][0] = 1
    assert canonical_minimal(renamed) != key


def test_published_circuit_search_masks_and_curves():
    root = Path(__file__).resolve().parents[1] / "data/wsp100/circuit-chains"
    for tag in (
        "matched",
        "single",
        "fresh",
        "localized",
        "confirmation",
        "four",
        "larger",
        "wide",
    ):
        report = json.loads((root / (tag + ".json")).read_text())
        for name, group in report["results"].items():
            drafts = set()
            for arm in group.values():
                if not isinstance(arm, dict):
                    continue
                scores = [row["exact"] for row in arm["curve"]]
                assert scores == sorted(scores)
                assert len(scores) <= report["rounds"] + 1
                mask = int(arm["mask"], 16)
                assert mask.bit_length() <= group["count"]
                assert mask.bit_count() == scores[-1]
                drafts.add(scores[0])
            assert len(drafts) <= 1
            if name == "trace":
                assert drafts == {5901} and group["count"] == 14397
            elif "exact" in group and drafts:
                assert drafts == {group["exact"]}


def play(machine, inputs):
    state = 0
    out = []
    for symbol in inputs:
        bit, state = machine[symbol][state]
        out.append(bit)
    return tuple(out)


def test_shortest_visible_failure_and_tie_order():
    rng = random.Random(67)

    def random_machine():
        return [[[rng.randrange(2), rng.randrange(2)] for _ in range(2)] for _ in range(4)]

    depths = set()
    for _ in range(256):
        target = random_machine()
        proposal = [[row.copy() for row in col] for col in target]
        for _ in range(rng.randrange(4)):
            proposal[rng.randrange(4)][rng.randrange(2)][rng.randrange(2)] ^= 1
        check = witness(proposal, target)
        shortest = next(
            (
                s
                for n in range(1, 4)
                for s in itertools.product(range(4), repeat=n)
                if play(target, s) != play(proposal, s)
            ),
            None,
        )
        if shortest is None:
            assert check is None
        else:
            assert check == (shortest, play(target, shortest))
            depths.add(len(shortest))
    assert depths == {1, 2, 3}


def test_published_paired_curves():
    root = Path(__file__).resolve().parents[1] / "data/wsp100/verified-programs"
    draft = None
    for tag in (
        "first",
        "trace-local",
        "varied-paired",
        "replay-paired",
        "expanded-paired",
        "shuffled",
    ):
        report = json.loads((root / (tag + ".json")).read_text())
        assert not report["development"] and report["test"] == 14397
        assert report["pairs"] == 7197
        for name, row in report["scores"].items():
            if name == "trace":
                draft = draft or row["draft_hex"]
                assert draft == row["draft_hex"]

            def mask(s):
                assert len(s) == 3600 and int(s[-1], 16) & 7 == 0
                return int(s, 16)

            start = mask(row["draft_hex"])
            for arm in ("feedback", "blind"):
                result = row[arm]
                final = mask(result["hex"])
                assert final & start == start
                curve = result["curve"]
                assert curve[0]["exact"] == start.bit_count()
                assert curve[-1]["exact"] == final.bit_count()
                assert len(curve) == report["rounds"] + 1
                for i, r in enumerate(curve):
                    assert sum(r["depth"]) + r["exact"] == report["test"]
                    if i:
                        assert r["exact"] >= curve[i - 1]["exact"]
                        assert r["fixed_witness"] <= sum(curve[i - 1]["depth"])
