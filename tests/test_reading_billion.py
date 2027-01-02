# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_8gpu as gpu
import correction_return
import public_boot


@pytest.mark.parametrize("name", sorted(gpu.SINGLE_RUNS))
def test_billion_receipt(name, monkeypatch):
    monkeypatch.setattr(correction_return, "PARAMETERS", 1)
    receipt = Path(__file__).resolve().parents[1] / "data/wsp100/restarts/run.json"
    info = {
        k: v for k, v in json.loads(receipt.read_text()).items() if not k.startswith("midpoint")
    }
    info.update(
        q8_bytes=5,
        parameters=1,
        recipe=name,
        root=gpu.public_root(name),
        sha256=hashlib.sha256(b"GGUF1").hexdigest(),
        targets=gpu.trial_budget(name),
        last_lr=gpu.trial_rate(gpu.trial_steps(name) - 1, name),
        answer_weight=gpu.ANSWER_WEIGHT.get(name, 32),
        train_seconds=177 if name in gpu.FIVE_MINUTE_RUNS else info["train_seconds"],
    )

    def unpack(**extra):
        return correction_return.unpack(json.dumps({**info, **extra}).encode() + b"\nGGUF1", name)

    assert unpack()[1] == (b"GGUF1",)
    for bad in [
        {"midpoint_targets": 10**9},
        {"targets": 2 * 10**9},
        {"targets": 10**9 if name in gpu.SHORT_RUNS else gpu.SHORT_BUDGET},
        {"last_lr": gpu.trial_rate(gpu.STEPS - 1, gpu.RESTARTS)},
        {"root": gpu.public_root(gpu.RESTARTS)},
        {"answer_weight": 32 if name == gpu.BLIND else 1},
        {"train_seconds": 300 if name in gpu.FIVE_MINUTE_RUNS else 360},
    ]:
        with pytest.raises(ValueError):
            unpack(**bad)


@pytest.mark.parametrize("name", gpu.SHORT_RUNS)
def test_short_schedule(name):
    args = ["cache-" + name, "kernels", "--profile", "ms-100m", "--public-mix", name]
    parsed = gpu.parse_args(args)
    assert parsed.steps == 1093 and parsed.fused_qk and parsed.rank_cache
    assert gpu.trial_budget(name) == 142857142
    assert gpu.trial_rate(54, name) > gpu.trial_rate(54, "format-base1b")
    assert gpu.trial_rate(1092, name) < 0.000061
    for bad in [["--steps", "1093"], ["--single"], ["--private-return"], ["--profile", "ms-50m"]]:
        with pytest.raises(SystemExit):
            gpu.parse_args(args + bad)


def test_no_split_in_short_reader():
    np = pytest.importorskip("numpy")
    pytest.importorskip("sentencepiece")
    import short_reader as short

    big = [1] + [44] * 1019 + [2]
    small = [1, 42, 8194]
    stream = np.array([3, *small, len(big), *big, 3, *small], dtype="<u2")
    packed = list(short.bins(stream))
    assert sorted(sum(map(len, group)) for group in packed) == [3, 1024]
    assert sum(int(doc[-1] == 8194) for group in packed for doc in group) == 2
    with pytest.raises(ValueError):
        list(short.bins(stream[:-1]))


def test_sequential_returns(tmp_path, monkeypatch):
    from nacl.public import PrivateKey

    monkeypatch.setattr(public_boot, "ROOT", tmp_path)
    monkeypatch.setattr(public_boot, "RAM", tmp_path)
    monkeypatch.setattr(public_boot, "SEALED", tmp_path / "sealed")
    calls = []
    monkeypatch.setattr(public_boot, "train_once", lambda *args: calls.append(args))
    for r in gpu.READING_RUNS:
        (tmp_path / f"recipient-{r}.pub").write_bytes(bytes(PrivateKey.generate().public_key))
    public_boot.run_jobs(gpu.READING_RUNS, sequential=True)
    assert [c[0] for c in calls] == list(gpu.READING_RUNS)
    assert len({c[2] for c in calls}) == 3


def test_public_lessons_keep_boundaries_and_unmarked_weights():
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("sentencepiece")
    import published_billion as data

    rows = np.full((3, gpu.LENGTH), 17, dtype="<u2")
    sample = [1] + [8] * (gpu.LENGTH - 3) + [2]
    stream = np.array([len(sample), *sample, 3, 1, 9, 2], dtype="<u2")
    assert data.replace_lesson_rows(rows, 1, stream) == gpu.LENGTH + 2
    assert (rows[0] == 17).all() and rows[1, -1] == 17
    assert rows[2, :4].tolist() == [1, 9, 2, 17]
    for bad in ([3, 1, 2], [3, 1, gpu.VOCAB, 2], [0], [2, 1, 8]):
        with pytest.raises(ValueError):
            data.replace_lesson_rows(rows, 1, np.array(bad))


def test_replay_checks_pins_lengths_and_marker_positions(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("sentencepiece")
    import published_billion as data

    original = np.zeros(4 + 2 * (gpu.LENGTH + 1), dtype="u1")
    original[4:].view("<u2")[3] = gpu.VOCAB + 1
    changed = original.copy()
    changed[8] = 12
    delta = tmp_path / "rank.zst"

    def check(current, pin=None):
        with data.pack.zstd.open(delta, "wb") as stream:
            stream.write(original ^ current)
        return data.decode_rank(delta, original, pin or hashlib.sha256(current).hexdigest(), 1)

    assert np.array_equal(check(changed), changed)
    with pytest.raises(ValueError, match="unverified rank"):
        check(changed, "0" * 64)
    changed[0] = 1
    with pytest.raises(ValueError, match="valid lengths"):
        check(changed)
    changed[0] = 0
    changed[10] = 2
    with pytest.raises(ValueError, match="weighted answer"):
        check(changed)


def test_dense_reader_heuristics():
    pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("sentencepiece")
    import dense_reader as dense

    passage = "In 2017 the research station measured seasonal changes in regional rainfall."
    assert dense.qualified(passage, passage) is None
    assert dense.qualified(passage, passage[:-1]) == "ending"
    assert dense.qualified(passage, passage.replace("2017", "2018")) == "new_number"
    assert dense.qualified(passage, passage + " Rates climbed 27%.") == "new_number"
    assert dense.qualified(passage, passage * 5) == "repetitive"
    assert dense.qualified(passage, "This explanation is unrelated.") == "weak_overlap"


def test_number_probe_edits_only_a_unique_unambiguous_span(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    import score_reading_billion as score

    q = "\nQuestion: How many seats?\nAnswer:"
    rows = [("earlier" + q, ["24"])] * 352 + [
        ("Paired 34" + q, ["34"]),
        ("In 2017 there were 34 seats." + q, ["34", "34"]),
        ("Twice 34 plus 34" + q, ["34"]),
        ("Too precise 34.8" + q, ["34"]),
        ("Other gold 34" + q, ["34", "about 34"]),
        ("Value 34" + q.replace("many", "many of the 34"), ["34"]),
    ]
    monkeypatch.setattr(score.reader_exam, "answerable_rows", lambda *_: iter(rows))
    monkeypatch.setattr(
        score.reader_exam, "paired_sample", lambda *a, **kw: [("Paired 34" + q, (), "", ())]
    )

    class Tok:
        def encode(self, text, add_bos):
            return list(text)

    (edit,) = list(score.number_edits(Tok(), None))
    before, a, after, b = edit
    assert a == "34" and b != a and b[0] == "3"
    assert before.replace(a, b) == after and after.endswith(q)
    monkeypatch.setattr(score, "batch_answer", lambda *_: [a, a])
    assert score.number_check(None, Tok(), None)["both"] == 0
    monkeypatch.setattr(score, "batch_answer", lambda *_: [a, b])
    assert score.number_check(None, Tok(), None)["both"] == 1


def test_balanced_curriculum_preserves_whole_examples():
    np = pytest.importorskip("numpy")
    pytest.importorskip("sentencepiece")
    pytest.importorskip("pyarrow")
    import balanced_reader as reader

    assert reader.eligible("Water expands when freezing.", "What expands?", "Water")
    assert not reader.eligible("Water expands.", "Does water expand?", "Water")
    assert not reader.eligible("Water expands.", "How many?", "5")
    assert not reader.eligible("100 items", "How many?", "10")
    assert not reader.eligible("Yes it expands", "Does it expand?", "yes")

    data = []
    for i in range(40):
        end = 2 + gpu.VOCAB if i < 20 else 2
        data.extend([600, 1, *([i + 10] * 598), end])
    groups = list(reader.arrange(np.array(data, dtype="<u2"), 100, 2027))
    assert len({i for i, _ in groups}) == 40
    assert sorted(doc[1] for _, group in groups for doc in group) == list(range(10, 50))
    assert sum(i < 60 and group[0][-1] > gpu.VOCAB for i, group in groups) == 9


def test_weighted_answer():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    ids = np.array([[[1, 2, gpu.VOCAB + 5, 7]]], dtype=np.int16)
    b = gpu.DeviceBatches(ids, np.array([[3]], dtype=np.int32), "cpu", answer_weight=4)
    x = torch.empty((1, 3), dtype=torch.long)
    y = torch.empty_like(x)
    weights = torch.empty_like(x, dtype=torch.bfloat16)
    b.copy(0, x, y, weights)
    assert weights.tolist() == [[1, 4, 1]]
    assert x.tolist() == [[1, 2, 5]]
    assert y.tolist() == [[2, 5, 7]]
