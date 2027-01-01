# SPDX-License-Identifier: Apache-2.0
import io
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import bridge_lookup
import bridge_tasks as tasks
import score_bridge

from mindseed import lookup


def test_bridge_mix_and_identity():
    info = json.loads((ROOT / "data/bridge-reader/inputs.json").read_text())
    targets = {k: sum(v["tokens"].values()) for k, v in info["sections"].items()}
    assert info["run"]["sha256"] == gpu.PUBLIC_RANKS[gpu.BRIDGE]
    assert info["base"] == gpu.PUBLIC_RANKS[gpu.BALANCED]
    assert gpu.public_root(gpu.BALANCED) != gpu.public_root(gpu.BRIDGE)
    assert sum(info["education"].values()) == 400_000_000
    assert targets["direct"] + info["existing_reading"] == targets["join"] == 200_000_000
    assert targets["search"] == 150_000_000
    assert targets["missing"] + info["existing_missing"] == 50_000_000
    assert info["run"]["targets"] == gpu.trial_budget(gpu.BRIDGE) == 10**9


def test_supporting_edges_and_missing_links():
    rng = random.Random(102)
    for relation in tasks.RELATIONS:
        for missing in (False, True):
            for _ in range(100):
                q, first, second, anchor, bridge, answer = tasks.scene(
                    rng, relation, 3, missing=missing
                )
                assert anchor in q
                assert any(anchor in line and bridge in line for line in first)
                assert len(first) == len(second) == 3
                if missing:
                    assert answer == "Not stated."
                    assert not any(bridge in line for line in second)
                else:
                    assert any(bridge in line and answer in line for line in second)
                assert "bag " not in q


def test_search_only_sees_prior_evidence():
    q = "Where was the designer of Solar born?"
    a, b = "Iris designed Solar.", "Iris was born in Lima."
    rows = list(tasks.episodes(q, a, b, "Solar", "Iris", "Lima"))
    assert rows[0] == ("Question: " + q + "\nSearch:", "Solar")
    assert rows[1] == (a + "\nQuestion: " + q + "\nSearch:", "Iris")
    assert rows[2] == (a + "\n" + b + "\nQuestion: " + q + "\nAnswer:", "Lima")


def test_framed_tail_swap_never_truncates():
    np = pytest.importorskip("numpy")
    pytest.importorskip("sentencepiece")
    from bridge_reader import framed

    out = io.BytesIO()
    records = [("test", np.arange(n, dtype="<u2")) for n in (20, 15, 25)]
    assert framed(records, 40, out)["tokens"] == {"test": 40}
    got = np.frombuffer(out.getvalue(), dtype="<u2")
    assert got[0] == 25 and got[26] == 15 and len(got) == 42
    with pytest.raises(ValueError, match="insufficient"):
        framed(records, 65, io.BytesIO())


def test_tool_only_accepts_evidence():
    assert bridge_lookup.completion_text(b" Harbor Garden [end of text]\n\n") == "Harbor Garden"
    assert bridge_lookup.completion_text(b" apple\n") == "apple"

    def rejected(*args):
        pytest.fail("model must not get an unrestricted search")

    for bad in ["out of scope", "stat", "who", "station*", "../station", "station\nstation"]:
        (result,) = bridge_lookup.follow(
            ["Who runs the station?"], lambda _, term=bad: [term], rejected
        )
        assert result["status"] == "invalid_query"
    hit = {"file": "stations.txt", "start": 15, "text": "Cit\u00e9 station: Lima."}
    assert bridge_lookup.cite("Lima", [hit])["start"] == 15 + len("Cit\u00e9 station: ".encode())
    assert bridge_lookup.cite("Lim", [hit]) is None
    assert bridge_lookup.cite("Madrid", [hit]) is None


def test_oracle_queries_reach_all_held_out_cities(tmp_path):
    cases = list(score_bridge.museums())
    libraries = score_bridge.libraries(tmp_path, cases)
    assert len(cases) == 256
    for i, (edition, q, city, first, _) in enumerate(cases):
        folder, manifest = libraries[edition]
        site, title = first.removesuffix(".").split(" displays ")
        responses = iter([title, site, city])

        def retrieve(_, term, folder=folder, manifest=manifest):
            return lookup.lookup(folder, manifest, term)["base"]

        (result,) = bridge_lookup.follow([q], lambda _, seq=responses: [next(seq)], retrieve)
        assert result["answer"] == city
        assert result["citation"]["file"] == "directory.txt"
        assert cases[i ^ 1][1] == q and cases[i ^ 1][2] != city
        assert cases[i ^ 2][1] == q and cases[i ^ 2][2] != city


def test_no_answer_without_second_source():
    hit = {"file": "title.txt", "start": 0, "text": "Alex published Solar."}
    responses = iter(["Solar", "Alex"])
    (result,) = bridge_lookup.follow(
        ["Who hired the publisher of Solar?"], lambda _: [next(responses)], lambda *_: [hit]
    )
    assert result["status"] == "no_evidence"
    assert "answer" not in result


def test_bag_oracle_swaps_and_hits():
    _, _, prompts, names = zip(*score_bridge.bags(), strict=True)
    keys, items = [], []
    for prompt, name in zip(prompts, names, strict=True):
        statements, question = prompt.split("\nQuestion: ")
        item = question.partition("?")[0].split()[-1]
        color = statements.partition(f" bag contains the {item}.")[0].split()[-1]
        assert f"{name} owns the {color} bag." in statements
        keys.append(color + " bag")
        items.append(item)
    # Every scene is independently searchable; no other scene may enter retrieval.
    calls = iter((items, keys, names))
    results = list(score_bridge.bag_search(prompts, names, lambda _: next(calls)))
    assert len(results) == 256 and all(results)


def test_name_link_never_guesses_between_new_names():
    q = "Who published Harbor Garden?"
    assert bridge_lookup.new_name(q, "Harbor Garden was written by Ann Davis.") == "Ann Davis"
    assert bridge_lookup.new_name(q, "Harbor Garden is missing.") == ""
    assert bridge_lookup.new_name(q, "Ann Davis worked with Zoe Hill.") == ""
