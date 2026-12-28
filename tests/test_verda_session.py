# SPDX-License-Identifier: Apache-2.0
"""Run a real mTLS session and sealed returns; substitute only hardware and training."""
import socket
import ssl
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
    assert client.MINIMUM_TCB == 0x7600000008010101
    report = bytearray(1184)
    report[0x188:0x18B] = bytes([26, 2, 1])
    report[0x1F9] = report[0x201] = 0x10
    for offset in (0x38, 0x180, 0x1E0, 0x1F0):
        report[offset:offset+8] = client.MINIMUM_TCB.to_bytes(8, "little")
    client.check_platform(report)
    for offset in (0x38, 0x180, 0x1E0, 0x1F0):
        bad = report.copy()
        bad[offset+7] = 0x77
        bad[offset+3] = 5
        with pytest.raises(ValueError, match="SNP 0x05 < 0x08"):
            client.check_platform(bad)
    for position in (0x188, 0x189, 0x18A, 0x1F9, 0x201):
        bad = report.copy()
        bad[position] = 0
        with pytest.raises(ValueError):
            client.check_platform(bad)


def test_ineligible_turin_report_never_starts_appraisal(monkeypatch, tmp_path):
    pytest.importorskip("nacl")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client

    report = bytearray(1184)
    report[0x188:0x18B] = client.TURIN_C1
    for pos in (0x38, 0x180, 0x1E0, 0x1F0):
        report[pos:pos+8] = (0x6100000005020301).to_bytes(8, "little")
    report[0x1F8] = report[0x200] = 0x3F
    (tmp_path / "snp.bin").write_bytes(report)
    monkeypatch.setattr(client.evidence, "verify", lambda *a, **kw: pytest.fail("unexpected lookup"))
    with pytest.raises(ValueError, match="unverified SNP report") as exc:
        client.appraise(tmp_path, "unused", None)
    for reason in ("launch SNP 0x05 < 0x08", "current microcode 0x61 < 0x76",
                   "launch missing AMD-SB-3059 bit 12"):
        assert reason in str(exc.value)


@pytest.mark.parametrize("failure", [None, "appraisal", "mode", "inventory", "disabled",
                                      "unknown", "duplicate", "inactive", "missing", "second",
                                      "preflight", "missing-gpu", "duplicate-gpu", "swapped",
                                      "delivery"])
def test_paired_session(monkeypatch, tmp_path, failure):
    pytest.importorskip("nacl")
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(str(ROOT / "verda"))
    import client
    import guest
    import session

    op = tmp_path / "operator"
    client.keypair(op)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.load_cert_chain(op / "client.crt", op / "client.key")
    changes = []
    jobs = []
    devices = [f"GPU-{i:08x}-aaaa-bbbb-cccc-123456789abc" for i in range(8)]
    queried = []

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
        profile = cmd[cmd.index("--profile")+1]
        jobs.append(profile)
        model = b"GGUF" + profile.encode()
        (guest.RETURN_DIR / (profile + ".gguf")).write_bytes(model)
        info = {"profile": profile, "q8_bytes": len(model),
                "root": mix.MS50_ROOT, "parameters": session.PROFILES[profile],
                "targets": 1_000_000_000}
        return SimpleNamespace(stdout=pack.canonical(info))

    def nvlink(index, uid, option):
        fault = failure if changes and index == 7 else None
        title = f"GPU {index}: NVIDIA B300 SXM6 AC (UUID: {uid})"
        if option == "--info":
            state = "enabled"
            if (fault == "disabled" or (fault == "second" and queried.count("--info") == 4)
                    or (fault == "delivery" and jobs)):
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
        state = "Ready" if changes else "Not Ready"
        return (f"CC State : ON\nMulti-GPU Mode : {mode}\nCPU CC Capabilities : AMD SEV-SNP\n"
                f"CC GPUs Ready State : {state}")

    monkeypatch.setattr(guest.evidence, "collect", collect)
    monkeypatch.setattr(guest, "run", run)
    monkeypatch.setattr(guest, "RETURN_DIR", tmp_path / "ram")
    monkeypatch.setattr(guest, "subprocess", SimpleNamespace(run=job, PIPE=-1, DEVNULL=-3))
    a, b = socket.socketpair()
    a.settimeout(4)
    b.settimeout(4)
    server, leaf = guest.slot_worker.identity(tmp_path)
    server.load_verify_locations(cafile=str(op / "client.crt"))
    server.verify_mode = ssl.CERT_REQUIRED

    def serve():
        with server.wrap_socket(a, server_side=True) as conn:
            guest.serve(conn, leaf, tmp_path)

    result_dir = tmp_path / "models"
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(serve)
        with context.wrap_socket(b) as peer:
            if not failure:
                client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
            elif failure == "appraisal":
                with pytest.raises(ValueError, match="untrusted"):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
            else:
                with pytest.raises((EOFError, OSError)):
                    client.receive_models(peer, output=result_dir, started=time.monotonic(), verify=verify)
        if not failure:
            pending.result()
            assert changes == ["1", "0"]
            assert queried == ["--info", "--status"] * 5
            for profile in session.PROFILES:
                assert (result_dir / f"{profile}.gguf").read_bytes() == b"GGUF" + profile.encode()
        elif failure == "appraisal":
            with pytest.raises((EOFError, OSError)):
                pending.result()
            assert not changes and not result_dir.exists()
        else:
            with pytest.raises(ValueError, match="Multi-GPU Mode|B300|NVLink"):
                pending.result()
            assert changes == ([] if failure in ("mode", "preflight") else ["1", "0"])
            assert jobs == (["ms-50m"] if failure in ("delivery", "second") else [])
            assert (result_dir / "ms-50m.gguf").exists() == (failure == "second")
            assert not (result_dir / "ms-100m.gguf").exists()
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
