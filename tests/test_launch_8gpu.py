# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import launch_8gpu as launcher

    monkeypatch.setattr(launcher, "socket", SimpleNamespace(if_nameindex=lambda: [(1, "lo")]))
    monkeypatch.setattr(launcher, "os", SimpleNamespace(environ={}))
    return launcher


def test_only_public_two_billion_boot_has_extended_deadline(launcher):
    args = ["cache-format-corrections", "kernels", "--public-mix",
            "format-corrections", "--profile", "ms-100m"]
    assert launcher.worker_timeout(args) == 840
    assert launcher.worker_timeout([s.replace("format-corrections","format-wsp100") for s in args]) == 840
    assert launcher.worker_timeout([s.replace("format-corrections","format-restarts") for s in args]) == 840
    assert launcher.worker_timeout(args + ["--private-return"]) == 410
    assert launcher.worker_timeout(args[:-2]) == 410


def test_rejects_network_or_nested_group(launcher):
    launcher.os.environ["RANK"] = "0"
    with pytest.raises(RuntimeError, match="isolated"):
        launcher.launch([])
    launcher.os.environ.clear()
    launcher.socket.if_nameindex = lambda: [(1, "lo"), (2, "eth0")]
    with pytest.raises(RuntimeError, match="isolated"):
        launcher.launch([])


@pytest.mark.parametrize("fault", [None, "exit", "timeout", "spawn"])
def test_worker_lifetime(monkeypatch, launcher, fault):
    children = []

    class Child:
        def __init__(self, command, *, stdin, env):
            rank = len(children)
            assert env["RANK"] == env["LOCAL_RANK"] == str(rank)
            assert env["MASTER_ADDR"] == "127.0.0.1" and env["WORLD_SIZE"] == "8"
            assert env["NCCL_SOCKET_IFNAME"] == "=lo" and env["NCCL_IB_DISABLE"] == "1"
            assert command[3].name == "bench_8gpu.py"
            assert command[4:] == ["mix", "kernels", "--private-return"]
            if fault == "spawn" and rank == 3:
                raise OSError
            self.code = 0 if not fault else (2 if fault == "exit" and rank == 5 else None)
            self.reaped = False
            children.append(self)

        def poll(self):
            return self.code

        def kill(self):
            self.code = -9

        def wait(self):
            self.reaped = True

    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(Popen=Child, DEVNULL=-3))
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=iter([0, 500]).__next__))
    args = ["mix", "kernels", "--private-return"]
    if fault:
        with pytest.raises({"exit": RuntimeError, "timeout": TimeoutError, "spawn": OSError}[fault]):
            launcher.launch(args)
    else:
        launcher.launch(args)
    assert len(children) == (3 if fault == "spawn" else 8)
    assert all(p.code is not None and p.reaped for p in children)
