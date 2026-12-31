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
        targets=10**9,
        last_lr=gpu.trial_rate(gpu.STEPS - 1, name),
        answer_weight=gpu.ANSWER_WEIGHT.get(name, 32),
    )

    def unpack(**extra):
        return correction_return.unpack(json.dumps({**info, **extra}).encode() + b"\nGGUF1", name)

    assert unpack()[1] == (b"GGUF1",)
    for bad in [
        {"midpoint_targets": 10**9},
        {"targets": 2 * 10**9},
        {"last_lr": gpu.trial_rate(gpu.STEPS - 1, gpu.RESTARTS)},
        {"root": gpu.public_root(gpu.RESTARTS)},
        {"answer_weight": 1},
        {"train_seconds": 360},
    ]:
        with pytest.raises(ValueError):
            unpack(**bad)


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
