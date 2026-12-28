# SPDX-License-Identifier: Apache-2.0
"""Run a real mTLS session and sealed returns; substitute only hardware and training."""
import errno
import json
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from mindseed import mix, pack

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_platform_policy(monkeypatch):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    assert client.GPU_MODEL == "GB110"
    assert client.evidence.MINIMUM_TCB == 0x7600000008010101
    report = bytearray(1184)
    report[8:16] = (0x20000).to_bytes(8, "little")
    report[0x188:0x18B] = bytes([26, 2, 1])
    report[0x1F9] = report[0x201] = 0x10
    for offset in (0x38, 0x180, 0x1E0, 0x1F0):
        report[offset:offset+8] = client.evidence.MINIMUM_TCB.to_bytes(8, "little")
    client.evidence.check_platform(report)
    for policy in (0, 0x30000, 0xa0000):
        bad = report.copy()
        bad[8:16] = policy.to_bytes(8, "little")
        with pytest.raises(ValueError, match="guest policy"):
            client.evidence.check_platform(bad)
    for offset in (0x38, 0x180, 0x1E0, 0x1F0):
        bad = report.copy()
        bad[offset+7] = 0x77
        bad[offset+3] = 5
        with pytest.raises(ValueError, match="SNP 0x05 < 0x08"):
            client.evidence.check_platform(bad)
    for position in (0x188, 0x189, 0x18A, 0x1F9, 0x201):
        bad = report.copy()
        bad[position] = 0
        with pytest.raises(ValueError):
            client.evidence.check_platform(bad)


def test_ineligible_turin_report_never_starts_appraisal(monkeypatch, tmp_path):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    report = bytearray(1184)
    report[8:16] = (0x30000).to_bytes(8, "little")
    report[0x188:0x18B] = client.evidence.TURIN_C1
    for pos in (0x38, 0x180, 0x1E0, 0x1F0):
        report[pos:pos+8] = (0x6100000005020301).to_bytes(8, "little")
    report[0x1F8] = report[0x200] = 0x3F
    (tmp_path / "snp.bin").write_bytes(report)
    monkeypatch.setattr(client.evidence, "verify", lambda *a, **kw: pytest.fail("unexpected lookup"))
    with pytest.raises(ValueError, match="unverified SNP report") as exc:
        client.appraise(tmp_path, "unused", None)
    for reason in ("guest policy 0x30000", "launch SNP 0x05 < 0x08", "current microcode 0x61 < 0x76",
                   "launch missing AMD-SB-3059 bit 12"):
        assert reason in str(exc.value)


def test_order_start(monkeypatch):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    monkeypatch.setattr(client, "time", SimpleNamespace(time=lambda: 1000, monotonic=lambda: 500))
    assert client.order_start(None) is None
    assert client.order_start(910) == 410
    for epoch in (0, -1, 1001, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="order time"):
            client.order_start(epoch)


def test_worker_readiness_allows_slow_connect_but_respects_deadline(monkeypatch):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    elapsed, attempts = [], []
    ready = SimpleNamespace(settimeout=lambda _: None)

    def connect(address, timeout):
        attempts.append(timeout)
        elapsed.append(min(4, timeout))
        if timeout < 4:
            raise TimeoutError
        return ready

    monkeypatch.setattr(client, "socket", SimpleNamespace(create_connection=connect))
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: sum(elapsed), sleep=elapsed.append))
    assert client.connect_worker("192.0.2.1", 230) is ready
    with pytest.raises(TimeoutError, match="timeout=1"):
        client.connect_worker("192.0.2.1", 1.5)
    assert attempts == [10, 1.5]
    assert sum(elapsed) == 5.5


def test_wait_for_listener_only(monkeypatch):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    waits, timeouts = [], []
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: sum(waits), sleep=waits.append))
    refused = ConnectionRefusedError(errno.ECONNREFUSED, "booting")
    ready = SimpleNamespace(settimeout=timeouts.append)
    attempts = iter([refused, TimeoutError(), ready, refused, refused, TimeoutError(),
                     OSError(errno.EHOSTUNREACH, "private address"),
                     PermissionError(errno.EACCES, "not allowed"), refused])

    def connect(address, timeout):
        assert address == ("192.0.2.1", 8443)
        assert 0 < timeout <= 10
        result = next(attempts)
        if isinstance(result, OSError):
            raise result
        return result

    monkeypatch.setattr(client, "socket", SimpleNamespace(create_connection=connect))
    assert client.connect_worker("192.0.2.1", 10) is ready
    assert timeouts == [10] and waits == [0.5, 0.5]
    with pytest.raises(TimeoutError, match="before attestation") as failure:
        client.connect_worker("192.0.2.1", 2)
    assert "ECONNREFUSED=2, timeout=1, EHOSTUNREACH=1; last=EHOSTUNREACH" in str(failure.value)
    assert "private address" not in str(failure.value)
    assert "192.0.2.1" not in str(failure.value)
    with pytest.raises(PermissionError):
        client.connect_worker("192.0.2.1", 10)
    with pytest.raises(ConnectionRefusedError):
        client.connect_worker("192.0.2.1", 0)
    with pytest.raises(ValueError):
        client.connect_worker("192.0.2.1", 301)
    assert sum(waits) == 3


def test_inventory_diagnostics_do_not_expose_driver_output(monkeypatch, tmp_path):
    pytest.importorskip("nacl")
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import guest
    import session

    rows = [f"NVIDIA B300 SXM6 AC, GPU-{i:08x}-aaaa-bbbb-cccc-123456789abc" for i in range(8)]
    sent = []
    monkeypatch.setattr(guest, "device_nodes", lambda: None)
    monkeypatch.setattr(session, "send", lambda _, payload: sent.append(payload))
    monkeypatch.setattr(guest.evidence, "collect", lambda *_: pytest.fail("unexpected collection"))
    for result, code in [
        (FileNotFoundError("private"), b"boot:smi-exec"),
        (subprocess.TimeoutExpired("private", 60), b"boot:smi-timeout"),
        (subprocess.CalledProcessError(12, "private"), b"boot:smi-12"),
        (subprocess.CalledProcessError(77, "private"), b"boot:smi-other"),
        (rows[:-1], b"boot:gpu-count"),
        ([rows[0].replace("B300", "H100"), *rows[1:]], b"boot:gpu-name"),
        (["B300, private", *rows[1:]], b"boot:gpu-uuid"),
        ([rows[1], *rows[1:]], b"boot:gpu-duplicate"),
    ]:
        def run(*args, value=result):
            if args[0] == "modprobe":
                return ""
            if isinstance(value, Exception):
                raise value
            return "\n".join(value)

        monkeypatch.setattr(guest, "run", run)
        with pytest.raises(guest.InventoryError):
            guest.prepare_evidence(None, tmp_path, "not-used")
        assert code in session.STARTUP_ERRORS and sent == [code]
        sent.clear()


@pytest.mark.parametrize("seconds,label", [(90, "listening"), (230, "listening-late")])
@pytest.mark.parametrize("reply", [True, False])
def test_listener_checks_only_configured_next_hop(monkeypatch, seconds, label, reply):
    pytest.importorskip("nacl")
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import guest

    steps = []

    def check(cmd, **kwargs):
        assert cmd == ["/bin/busybox", "arping", "-q", "-f", "-c", "3", "-w", "3",
                       "-I", "eth0", "192.0.2.1"]
        assert kwargs["check"] and kwargs["timeout"] == 4
        steps.append("check")
        if not reply:
            raise OSError("no response")

    monkeypatch.setattr(guest, "time", SimpleNamespace(monotonic=lambda: seconds))
    monkeypatch.setattr(guest, "stage", steps.append)
    monkeypatch.setattr(guest.subprocess, "run", check)
    result = guest.listener_status("eth0", guest.ipaddress.IPv4Address("192.0.2.1"))
    assert result == (label if reply else label + "-no-reply")
    assert steps == ["gateway", "check"]


def test_guest_creates_nodes_without_udev(monkeypatch, tmp_path):
    pytest.importorskip("nacl")
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import guest

    (tmp_path / "dev").mkdir()
    (tmp_path / "run").mkdir()
    devices = set()

    def path(*parts):
        target = Path(*parts)
        if len(parts) == 1:
            return tmp_path / target.relative_to("/")
        return SimpleNamespace(is_char_device=lambda: target.name in devices)

    def helper(command, *args):
        assert command == "nvidia-modprobe"
        assert (tmp_path / "dev/char").is_dir()
        if args == ("-u", "-c", "0"):
            devices.update(("nvidia-uvm", "nvidia-uvm-tools"))
            return
        assert args[::2] == ("-c",) * 9
        devices.update("nvidiactl" if n == "255" else f"nvidia{n}" for n in args[1::2])

    monkeypatch.setattr(guest, "Path", path)
    monkeypatch.setattr(guest, "run", helper)
    guest.device_nodes()
    assert len(devices) == 11
    devices.remove("nvidia-uvm")
    monkeypatch.setattr(guest, "run", lambda *_: None)
    with pytest.raises(ValueError, match="missing NVIDIA character device"):
        guest.device_nodes()


@pytest.mark.parametrize("failure", [None, "sev", "driver", "devices", "appraisal", "mode", "inventory", "disabled",
                                      "unknown", "duplicate", "inactive", "missing", "shutdown",
                                      "preflight", "missing-gpu", "duplicate-gpu", "swapped",
                                      "delivery", "wrong-model", "interrupted", "network",
                                      "not-preloaded", "stale-kernel", "kernel-missing", "readback", "proof-only"])
def test_single_session(monkeypatch, tmp_path, failure):
    pytest.importorskip("nacl")
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client
    import guest
    import session

    if failure == "stale-kernel":
        monkeypatch.setattr(client, "bench_8gpu", SimpleNamespace(MEASURED_KERNELS={"old": "pin"}))
    op = tmp_path / "operator"
    client.keypair(op)
    context, ca, _ = client.operator_context(op)
    changes = []
    isolation = []
    jobs = []
    devices = [f"GPU-{i:08x}-aaaa-bbbb-cccc-123456789abc" for i in range(8)]
    queried = []
    # Size of the real MS-50M Q8 export. No model or credentials needed in CI.
    model = b"GGUF" + bytes(52_615_964 if failure is None else 128)

    def collect(folder, challenge):
        folder.mkdir()
        (folder / "snp.bin").write_text(challenge)
        (folder / "gpu.json").write_text("[]")

    def verify(folder, challenge):
        assert (folder / "snp.bin").read_text() == challenge
        if failure == "appraisal":
            raise ValueError("untrusted")

    def job(cmd, **kwargs):
        assert "--private-return" in cmd
        assert cmd[3] == guest.ROOT / "scripts/launch_8gpu.py"
        assert isolation == ["newnet", "loopback"]
        profile = cmd[cmd.index("--profile")+1]
        assert profile == "ms-50m" and "--steps" not in cmd
        jobs.append(profile)
        (guest.RETURN_DIR / (profile + ".gguf")).write_bytes(model)
        info = {"profile": "ms-100m" if failure == "wrong-model" else profile,
                "q8_bytes": len(model), "root": mix.MS50_ROOT, "parameters": 49_297_408,
                "targets": 1_000_000_000, "rank_cache": failure != "not-preloaded",
                "client_stages_seconds": {"claimed": -10}, "under_five_minutes": True}
        if failure != "kernel-missing":
            info["kernel_sha256"] = guest.bench_8gpu.MEASURED_KERNELS
        return SimpleNamespace(stdout=pack.canonical(info))

    def nvlink(index, uid, option):
        fault = failure if changes and index == 7 else None
        title = f"GPU {index}: NVIDIA B300 SXM6 AC (UUID: {uid})"
        if option == "--info":
            state = "enabled"
            if fault == "disabled" or (fault == "delivery" and jobs):
                state = "disabled"
            if fault == "unknown" or (failure == "preflight" and index == 7):
                state = "N/A"
            return f"{title}\n\t Nvlink Version: 5.0\n\t NVLink Encryption: {state}\n"
        assert option == "--status"
        rows = [f"\t Link {i}: 53.125 GB/s" for i in range(18)]
        if fault == "duplicate":
            rows[-1] = rows[0]
        if fault == "inactive":
            rows[-1] = "  Link 17: <inactive>"
        if fault == "missing":
            rows.pop()
        return "\n".join([title, *rows, ""])

    def run(*args):
        if args[0] == "modprobe":
            if (failure, args[1]) in (("sev", "sev-guest"), ("driver", "nvidia")):
                raise OSError("sensitive diagnostic")
            return ""
        if args == ("ip", "link", "set", "lo", "up"):
            assert not changes
            isolation.append("loopback")
            return ""
        if "--query-gpu=name,uuid" in args:
            rows = [f"NVIDIA B300 SXM6 AC, {uid}" for uid in devices]
            if changes and failure == "inventory":
                rows[7] = rows[0]
            return "\n".join(rows)
        if "-srs" in args:
            changes.append(args[-1])
            return ""
        if args[1] == "nvlink":
            queried.append(args[-1])
            ids = devices.copy()
            if changes and failure == "duplicate-gpu":
                ids[-1] = ids[0]
            if changes and failure == "missing-gpu":
                ids.pop()
            if changes and failure == "swapped" and args[-1] == "--status":
                ids.reverse()
            return "".join(nvlink(i, uid, args[-1]) for i, uid in enumerate(ids))
        mode = "None" if failure == "mode" else "NVLE"
        state = "Ready" if changes == ["1"] or (failure == "shutdown" and changes) else "Not Ready"
        return (f"CC State : ON\nMulti-GPU Mode : {mode}\nCPU CC Capabilities : AMD SEV-SNP\n"
                f"CC GPUs Ready State : {state}")

    interfaces = [(1, "lo"), (2, "eth0")] if failure == "network" else [(1, "lo")]
    monkeypatch.setattr(guest, "os", SimpleNamespace(unshare=isolation.append, CLONE_NEWNET="newnet"))
    monkeypatch.setattr(guest.os, "environ", {}, raising=False)
    monkeypatch.setattr(guest, "socket", SimpleNamespace(if_nameindex=lambda: interfaces))
    monkeypatch.setattr(guest.evidence, "collect", collect)
    monkeypatch.setattr(guest, "run", run)
    def nodes():
        if failure == "devices":
            raise OSError("sensitive diagnostic")

    monkeypatch.setattr(guest, "device_nodes", nodes)
    monkeypatch.setattr(guest, "RETURN_DIR", tmp_path / "ram")
    monkeypatch.setattr(guest, "subprocess", SimpleNamespace(run=job, PIPE=-1, DEVNULL=-3,
                                                            SubprocessError=guest.subprocess.SubprocessError))
    send = session.send

    def checked_send(conn, data):
        if jobs and len(data) > 32:
            assert changes == ["1", "0"] and not guest.RETURN_DIR.exists()
            if failure == "interrupted":
                conn.sendall(len(data).to_bytes(4, "big") + data[:10])
                raise EOFError("simulated interrupted return")
        send(conn, data)

    monkeypatch.setattr(session, "send", checked_send)
    a, b = socket.socketpair()
    a.settimeout(15)
    b.settimeout(15)
    server, leaf = guest.slot_worker.identity(tmp_path)
    guest.operator_auth.require_operator(server, ca)

    def serve():
        with server.wrap_socket(a, server_side=True) as conn:
            guest.operator_auth.check_peer(conn, ca)
            guest.serve(conn, leaf, tmp_path)

    result_dir = tmp_path / "models"
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(serve)
        with context.wrap_socket(b) as peer:
            if not failure:
                start = time.monotonic()
                client.receive_models(peer, output=result_dir, started=start, verify=verify,
                                      ordered=start-300)
            elif failure in ("sev", "driver", "devices"):
                name = "nvidia" if failure == "driver" else failure
                with pytest.raises(ValueError, match=f"^unattested worker stopped at boot:{name}$"):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(),
                                          verify=lambda *_: pytest.fail("unexpected appraisal"))
            elif failure == "proof-only":
                checked = []
                client.receive_models(peer, output=None, started=time.monotonic(),
                                      verify=lambda *args: checked.append(verify(*args)), verify_only=True)
                assert len(checked) == 1
            elif failure == "appraisal":
                with pytest.raises(ValueError, match="untrusted"):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
            elif failure in ("readback", "stale-kernel"):
                error = "missing preloaded"
                if failure == "readback":
                    monkeypatch.setattr(client.image, "sha256", lambda _: "incorrect")
                    error = "cached model digest mismatch"
                with pytest.raises(ValueError, match=error):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
            else:
                with pytest.raises((EOFError, OSError)):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
        if not failure:
            pending.result()
            assert changes == ["1", "0"]
            assert jobs == ["ms-50m"]
            assert queried == ["--info", "--status"] * 3
            assert (result_dir / "ms-50m.gguf").read_bytes() == model
            receipt = json.loads((result_dir / "ms-50m.json").read_bytes())
            assert receipt["order_to_connect_seconds"] == 300
            assert receipt["order_to_cache_seconds"] == pytest.approx(
                receipt["connect_to_cache_seconds"] + 300)
            assert receipt["under_five_minutes"] is False
            stages = receipt["client_stages_seconds"]
            assert "claimed" not in stages and all(x >= 0 for x in stages.values())
            assert sum(stages.values()) == pytest.approx(receipt["connect_to_cache_seconds"])
            delivery = stages["wait_for_result"] + stages["download"] + stages["decrypt_and_cache"]
            assert delivery == pytest.approx(receipt["job_to_cache_seconds"])
            assert receipt["process_seconds"] >= 0
            assert receipt["kernel_sha256"] == client.bench_8gpu.MEASURED_KERNELS
            assert not (result_dir / "ms-100m.gguf").exists()
        elif failure in ("sev", "driver", "devices"):
            with pytest.raises(OSError, match="sensitive diagnostic"):
                pending.result()
            assert not changes and not jobs and not result_dir.exists()
        elif failure in ("appraisal", "proof-only", "readback", "stale-kernel"):
            with pytest.raises((EOFError, OSError)):
                pending.result()
            if failure in ("appraisal", "proof-only"):
                assert not changes and not jobs
            else:
                assert changes == ["1", "0"]
            assert not result_dir.exists() or not list(result_dir.iterdir())
        else:
            with pytest.raises((ValueError, EOFError),
                               match="Multi-GPU Mode|B300|NVLink|Ready State|receipt|interrupted|network"):
                pending.result()
            assert changes == ([] if failure in ("mode", "preflight", "network") else ["1", "0"])
            started = failure in ("delivery", "shutdown", "wrong-model", "interrupted",
                                  "not-preloaded", "kernel-missing")
            assert jobs == (["ms-50m"] if started else [])
            assert not result_dir.exists()
        assert not guest.RETURN_DIR.exists()


def test_short_run_not_accepted_as_complete(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import session

    receipt = {"profile": "ms-50m", "parameters": 49_297_408, "targets": 131_072,
               "root": mix.MS50_ROOT, "sha256": pack.digest(b"GGUF"), "q8_bytes": 4}
    with pytest.raises(ValueError, match="inconsistent"):
        session.result(pack.canonical(receipt) + b"\nGGUF", "ms-50m", mix.MS50_ROOT)


def test_evaluation_prefixes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import evaluate

    assert len(evaluate.PROBES) == 12
    paris = evaluate.PROBES[0][2]
    assert evaluate.score(" Paris.\n", paris)["prefix_hit"]
    for bad in ("   ", "Parisian", " Paris" * 6):
        assert not evaluate.score(bad, paris)["prefix_hit"]
    assert not evaluate.score("5.3", evaluate.PROBES[4][2])["prefix_hit"]
    assert not evaluate.score("items[0] + 1", evaluate.PROBES[-1][2])["prefix_hit"]


def test_disk_hashes_cover_exact_partition_across_chunks(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import image

    monkeypatch.setattr(image, "MIB", 16)
    prefix = bytes(389 * 16)
    payload = bytes(range(9 * 16))
    trailer = b"z" * (3 * 16)
    path = tmp_path / "mindseed.raw"
    for blob in (prefix + payload + trailer,
                 b"x" + prefix[1:] + payload + trailer,
                 prefix + payload + trailer[:-1] + b"x"):
        path.write_bytes(blob)
        assert image.disk_digests(path) == (pack.digest(blob), pack.digest(payload))
    for blob in (prefix + trailer, prefix + payload + trailer[:-1]):
        path.write_bytes(blob)
        with pytest.raises(ValueError, match="disk size"):
            image.disk_digests(path)


def test_boot_receipt_binds_partition_and_init(monkeypatch, tmp_path):
    import gzip

    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import image

    monkeypatch.setattr(image, "MIB", 16)
    payload = b"a" * 16
    files = {"vmlinuz": b"kernel", "mindseed.raw": bytes(389*16) + payload + bytes(3*16),
             "initrd.img": gzip.compress(pack.digest(payload).encode() + b"  /ram/root.sq\n")}

    def write():
        pins = {"root.sq": pack.digest(payload)}
        for name, blob in files.items():
            (tmp_path / name).write_bytes(blob)
            pins[name] = pack.digest(blob)
        (tmp_path / "hashes.json").write_bytes(pack.canonical(pins))

    write()
    image.verify_disk(tmp_path)
    files["initrd.img"] = gzip.compress(b"arbitrary root")
    write()
    with pytest.raises(ValueError, match="initramfs"):
        image.verify_disk(tmp_path)
    files["mindseed.raw"] = bytes(393*16)
    write()
    with pytest.raises(ValueError, match="partition"):
        image.verify_disk(tmp_path)
