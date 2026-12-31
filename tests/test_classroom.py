# SPDX-License-Identifier: Apache-2.0
import hashlib
import re
from pathlib import Path

import pytest

from mindseed import mix, pack


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_classroom

    return prepare_classroom


def test_public_mixes_isolated(recipe):
    import bench_8gpu as gpu

    assert gpu.public_root("education") == mix.MS50_ROOT
    assert len({gpu.public_root(name) for name in gpu.PUBLIC_RANKS}) == len(gpu.PUBLIC_RANKS)
    for name, pin in gpu.PUBLIC_RANKS.items():
        assert gpu.RANK_PINS[gpu.public_root(name)] == pin
        args = ["mix", "kernels", "--public-mix", name]
        wide = name in gpu.WIDE_RECIPES
        if wide:
            args += ["--profile", "ms-100m"]
        job = gpu.parse_args(args)
        steps = 1093 if name in gpu.SHORT_RUNS else (15260 if name in gpu.DOUBLE_RUNS else 7630)
        assert job.rank_cache and job.fused_qk and job.steps == steps
        for extra in (["--private-return"], ["--classroom"], ["--steps", "128"],
                      ["--profile", "ms-50m" if wide else "ms-100m"], ["--timings"], ["--vector-loss"]):
            with pytest.raises(SystemExit):
                gpu.parse_args(args + extra)


def test_classroom_isolated(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_8gpu as gpu

    args = ["mix", "kernels", "--classroom"]
    assert gpu.parse_args(args).steps == 7630
    assert gpu.parse_args(args + ["--timings", "--steps", "64", "--vector-loss"]).timings
    for flags in (["--private-return"], ["--profile", "ms-100m"], ["--steps", "40"],
                  ["--overlap-grad"], ["--vector-loss"], ["--timings"], ["--pack-projections"]):
        with pytest.raises(SystemExit):
            gpu.parse_args(args + flags)
    manifest = {"format": "mindseed/classroom-1b-v1",
                "base_root": mix.MS50_ROOT, "targets": mix.TARGETS}
    root = pack.digest(pack.canonical(manifest))
    manifest["root"] = root
    path = tmp_path / "mix.json"
    path.write_bytes(pack.canonical(manifest))
    monkeypatch.setattr(gpu, "CLASSROOM_ROOT", root)
    assert gpu.classroom_manifest(tmp_path) == manifest
    with pytest.raises(ValueError):
        mix.load(tmp_path)
    manifest["base_root"] = "a" * 64
    path.write_bytes(pack.canonical(manifest))
    with pytest.raises(ValueError, match="unapproved"):
        gpu.classroom_manifest(tmp_path)


def test_classroom_budget_and_windows(recipe):
    assert sum(recipe.TARGETS.values()) == 10**9
    assert recipe.TARGETS["python-edu"] == mix.TARGETS["python-edu"]
    assert [v % 1024 for v in recipe.TARGETS.values() if v % 1024] == [512]


def test_packed_projections_preserve_logits_gradients_and_export_names():
    torch = pytest.importorskip("torch")
    from mindseed import train

    model = train.Decoder((32, 2, 4, 96, 64, 16), 64)
    tokens = torch.arange(32).reshape(2, 16)
    baseline = model(tokens)
    baseline.square().mean().backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    for layer in model.blk:
        layer.pack_projections = True
    packed = model(tokens)
    torch.testing.assert_close(packed, baseline)
    packed.square().mean().backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, gradients.pop(name))
    assert not gradients


def test_selection_rejects_eval_duplicates_and_lower_scores(recipe, tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    def sample(held):
        return next(str(i) for i in range(999) if (hashlib.sha256(str(i).encode()).digest()[0] < 4) == held)

    doc = sample(False)
    rows = [{"text": text, "metadata": {"score": score, "token_count": 500, "language_score": .95}}
            for text, score in [(doc, 3.), (doc, 4.), (sample(True), 4.), ("bad", 2.8),
                                ("ignore: What   IS\nthe correct answer?", 4.)]]
    path = tmp_path / "docs.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    exclude = recipe.Exclude(["What is the correct answer?"])
    assert list(recipe.selected(pq.ParquetFile(path), "web", set(), exclude)) == [[doc]]
    assert exclude.filter(["What is the correct question?"]) == ["What is the correct question?"]
    assert exclude.excluded == 1


def test_exercises_and_score(recipe):
    import score_classroom as scoring

    assert len(set(scoring.arithmetic())) == 100
    for op, a, b, answer in scoring.arithmetic():
        assert recipe.held_pair(a, b) and recipe.held_pair(b, a)
        assert scoring.correct_integer(f" {answer}.\n", answer)
        for bad in ("", "abc", f"{answer}0", f"{answer}.2"):
            assert not scoring.correct_integer(bad, answer)
    for group in next(recipe.exercises()):
        for left, op, right, answer in re.findall(r"(\d+) ([-*/+]) (\d+) = (\d+)", group):
            a, b = int(left), int(right)
            assert not recipe.held_pair(a, b)
            assert int(answer) == {"+": a+b, "-": a-b, "*": a*b, "/": a/b}[op]


@pytest.mark.parametrize("metal", [False, True])
def test_arc_device_preserves_fixed_scoring(monkeypatch, recipe, metal):
    import score_classroom as scoring

    monkeypatch.setattr(scoring, "arc_questions", lambda path, test: ["q1", "q2"])
    monkeypatch.setattr(scoring.local, "runtime", lambda tools, name: name)

    def fake_score(cmd, **kwargs):
        assert cmd[cmd.index("--device") + 1] == ("MTL0" if metal else "none")
        assert cmd[cmd.index("--gpu-layers") + 1] == ("99" if metal else "0")
        assert "--offline" in cmd
        assert cmd[cmd.index("--hellaswag-tasks") + 1] == "2"
        return b"1\t100.00%\t[\n2\t50.00%\t[\n"

    monkeypatch.setattr(scoring.subprocess, "check_output", fake_score)
    assert scoring.arc("model", None, "test", test=True, metal=metal) == [1, 0]


def test_arc_reference_sample(monkeypatch, recipe):
    import score_classroom as scoring

    monkeypatch.setattr(scoring, "arc_questions", lambda path, test: list(map(str, range(2365))))
    monkeypatch.setattr(scoring.local, "runtime", lambda tools, name: name)

    def fake_score(cmd, **kwargs):
        data = Path(cmd[cmd.index("-f") + 1]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == (
            "83573c1dd647c66ddf375ad5c7d44ed87049f0dfc55a4cdb71f06976974f9657")
        return "".join(f"{i}\t100.00%\t[\n" for i in range(1, 101)).encode()

    monkeypatch.setattr(scoring.subprocess, "check_output", fake_score)
    assert scoring.arc("model", None, "test", test=True, sample=True) == [1] * 100
    with pytest.raises(ValueError, match="test only"):
        scoring.arc("model", None, "test", sample=True)


def test_paired_accuracy(recipe):
    import score_classroom as scoring

    assert scoring.paired("0000", "1111") == {
        "wins": 4, "losses": 0, "delta_pp": 100.0, "p": 0.125}
    for answers in ("1001", "0110"):
        tie = scoring.paired("1001", answers)
        assert tie["delta_pp"] == 0 and tie["p"] == 1
    with pytest.raises(ValueError):
        scoring.paired("001", "00")
    with pytest.raises(ValueError):
        scoring.paired("00", "1?")
