# SPDX-License-Identifier: Apache-2.0
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_8gpu as gpu
import score_titles


def reader():
    pytest.importorskip("sentencepiece")
    import relay_reader

    return relay_reader


def test_support_requires_every_edge_and_no_leaks():
    r = reader()
    row = [
        "Where was Lake Hill designed?",
        "Lake Hill was designed by Joy Grant.",
        "Joy Grant built it in Lisbon.",
        "Lake Hill",
        "Joy Grant",
        "Lisbon",
    ]
    assert r.supported(*row)
    for field, bad in (
        (0, "Where was Joy Grant?"),
        (1, "Lake Hill is in Lisbon."),
        (2, "Joy Grant worked in Berlin."),
        (3, "Lak"),
        (4, "Joy Gran"),
        (5, "Lis"),
    ):
        altered = row.copy()
        altered[field] = bad
        assert not r.supported(*altered)


def test_neon_examples_reproducible_and_supported():
    import neon_lessons

    r = reader()

    def sample():
        return list(itertools.islice(neon_lessons.lessons(random.Random(810)), 1000))

    rows = sample()
    assert rows == sample()
    assert len(set(rows)) >= 995
    assert sum(r.supported(*row) for row in rows) >= 950


def test_weight_preserves_actual_tokens_and_all_real_marks():
    r = reader()
    raw = r.np.array([1, 24, 4 + r.MARK, 2 + r.MARK], dtype="<u2")
    rows = list(r.weight([("squad", raw), ("hotpot", raw)] + [("generated", raw)] * 500, 17))
    assert all((row % r.MARK == raw % r.MARK).all() for _, row in rows)
    assert all((row == raw).all() for _, row in rows[:2])
    assert 30 < sum(tag == "generated" for tag, _ in rows) < 95


def test_rivals_keep_answer_and_same_article():
    r = reader()
    source = [
        ("[Day] The sky is blue.\nQuestion: What color?\nAnswer:", ["blue"]),
        ("[Day] Light rays scatter.\nQuestion: What scatters?\nAnswer:", ["Light"]),
        ("[Other] Ocean depths.\nQuestion: What?\nAnswer:", ["Ocean"]),
    ]

    class Held:
        def matches(self, text):
            return False

    pairs = list(r.rivals(source, Held(), random.Random(9)))
    assert len(pairs) == 2
    for _, (context, answer) in pairs:
        assert context.count("[Day]") == 2 and "[Other]" not in context
        assert context.count(answer) == 1


def test_relay_manifest_and_split():
    meta = ROOT / "data/relay-reader"
    info = json.loads((meta / "inputs.json").read_text())
    sections = info["sections"].values()
    assert (
        sum(info["background"].values())
        + info["base_lessons"]
        + sum(sum(d["tokens"].values()) for d in sections)
        == gpu.BUDGET
    )
    assert info["run"]["sha256"] == gpu.PUBLIC_RANKS[gpu.RELAY]
    assert info["run"]["marked"] < 4_000_000
    assert info["run"]["targets"] == 10**9
    assert score_titles.COUNT == 512


def test_published_lookup_scores_match_the_models_and_the_same_questions():
    report = json.loads((ROOT / "data/relay-reader/results.json").read_bytes())
    assert report["training"]["sha256"] == report["reading"]["relay"]["sha256"]
    for model in ("balanced", "bridge", "relay"):
        expected = report["reading"][model]
        for section in ("controlled", "titles", "lookups"):
            record = report[section][model]
            assert record["sha256"] == expected["sha256"]
            assert record["recipe"] == expected["recipe"]
            if section == "controlled":
                continue
            scores = record["scores"]
            assert scores["split_sha256"] == score_titles.PIN
            assert scores["ids_sha256"] == score_titles.IDS
            for metric in scores.values():
                if isinstance(metric, dict) and "order" in metric:
                    assert len(metric["order"]) == metric["n"] == score_titles.COUNT
                    assert set(metric["order"]) <= {"0", "1"}
                    assert metric["correct"] == metric["order"].count("1")
        index = report["lookups"][model]["scores"]
        assert sum(index["wrong_spans"].values()) == index["link_errors"]["other"]
        assert (
            sum(index["link_errors"].values())
            == index["first"]["correct"] - index["both"]["correct"]
        )
        for i, bit in enumerate(index["grounded"]["order"]):
            if bit == "1":
                assert index["both"]["order"][i] == index["cited"]["order"][i] == "1"


def test_strict_title_score_requires_all_steps_on_the_same_row(monkeypatch):
    link = "one\nQuestion: q\nSearch:"
    both = "one\ntwo\nQuestion: q\nAnswer:"
    rows = [(str(i), "start", link, both, "A", "B", "C") for i in range(4)]
    monkeypatch.setattr(score_titles, "cases", lambda *_: rows)
    monkeypatch.setattr(score_titles, "COUNT", len(rows))
    digest = hashlib.sha256(b"0\n1\n2\n3").hexdigest()
    monkeypatch.setattr(score_titles, "IDS", digest)
    guesses = {
        "start": "aXAA",
        link: "BBXB",
        both: "CCCX",
        "one\nQuestion: q\nAnswer:": ["Not stated."] * 4,
        "two\nQuestion: q\nAnswer:": "CCXX",
    }
    report = score_titles.evaluate(None, None, lambda prompts: guesses[prompts[0]], str.lower)
    assert report["two_titles"]["correct"] == 2
    assert report["all_three"]["order"] == "1000"
    assert report["answer_first_only"]["correct"] == 0
    assert report["abstain_first_only"]["correct"] == 4
    assert report["answer_second_only"]["correct"] == 2
    rows.reverse()
    with pytest.raises(ValueError, match="changed evaluation sample"):
        score_titles.evaluate(None, None, None, None)


def test_index_never_chooses_between_ambiguous_titles():
    doc = {
        "title": ["City", "city", "CITY", "Town", "Town"],
        "sentences": [["South"], ["North"], ["South"], ["East"], ["East"]],
    }
    assert score_titles.title_index([doc]) == {"town": "East"}


def test_link_error_counts_only_failures_after_reaching_the_correct_first_document():
    rows = [
        {"steps": [{"query": q} for q in terms]}
        for terms in ((), ("A", "B"), ("A", "a"), ("A",), ("A", "C"))
    ]
    counts = score_titles.link_errors(
        rows, [False, True, True, True, True], [False, True, False, False, False]
    )
    assert counts == {"repeated": 1, "invalid": 1, "other": 1}


def test_citation_is_not_enough_for_grounded_lookup(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    doc = {
        "title": ["Lake Hall", "West Bank", "East Bank"],
        "sentences": [
            ["Lake Hall moved from West Bank to East Bank."],
            ["West Bank is on Main Street."],
            ["East Bank is on Main Street."],
        ],
    }
    path = tmp_path / "tiny.parquet"
    pq.write_table(pa.table({"context": [doc]}), path)
    question = "Question: Where is Lake Hall now?\nSearch:"
    row = ("id", question, None, None, "Lake Hall", "East Bank", "Main Street")
    monkeypatch.setattr(score_titles, "cases", lambda *_: [row])
    monkeypatch.setattr(score_titles, "IDS", hashlib.sha256(b"id").hexdigest())

    class Tokens:
        def encode(self, prompts, **kwargs):
            return [p.split() for p in prompts]

    for title, expected in (("East Bank", 1), ("West Bank", 0)):
        replies = iter(["Lake Hall", title, "Main Street"])
        report = score_titles.lookup(path, Tokens(), lambda _, seq=replies: [next(seq)], str.lower)
        assert report["cited"]["correct"] == 1
        assert report["grounded"]["correct"] == expected
        assert report["wrong_spans"].get("different_span", 0) == 1 - expected
