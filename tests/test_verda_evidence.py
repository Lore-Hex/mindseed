# SPDX-License-Identifier: Apache-2.0
"""Offline policy tests. Synthetic claims are not hardware verification."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verda_evidence as ve

SESSION = ve.nonce("a1" * 32, "b2" * 32)
MODE = """CC State : ON
Multi-GPU Mode : NVLE
CPU CC Capabilities : AMD SEV-SNP
CC GPUs Ready State : Not Ready"""


def test_mode_and_binding():
    for domain in (b"mindseed/verda/b300/nvle/v2\0", b"mindseed/verda/b300/nvle/ms-50m/1b/v3\0",
                   b"mindseed/verda/b300/nvle/ms-50m/1b/fused/v4\0",
                   b"mindseed/verda/b300/nvle/ms-50m/1b/fused/v5\0"):
        legacy = domain + bytes.fromhex("a1"*32 + "b2"*32)
        assert SESSION != hashlib.sha256(legacy).hexdigest()
    ve.check_mode(MODE)
    for bad in (MODE.replace("NVLE", "PPCIE"), MODE.replace("NVLE", "None"), MODE.replace("ON", "OFF"),
                MODE.replace("Not Ready", "Ready"), MODE + "\nCC State : ON"):
        with pytest.raises(ValueError):
            ve.check_mode(bad)
    binding = ve.report_data(SESSION, b"gpu")
    assert len(binding) == 64
    assert binding != ve.report_data(ve.nonce("a1"*32, "c3"*32), b"gpu")
    assert binding != ve.report_data(ve.nonce("d4"*32, "b2"*32), b"gpu")
    assert binding != ve.report_data(SESSION, b"gpu2")


def test_stock_preflight_is_cpu_only_and_never_accepts_a_workload_receipt(monkeypatch, tmp_path):
    raw = bytearray(ve.REPORT_SIZE)
    raw[8:16] = (0x20000).to_bytes(8, "little")
    raw[0x188:0x18B] = ve.TURIN_C1
    raw[0x1F9] = raw[0x201] = 0x10
    for offset in (0x38, 0x180, 0x1E0, 0x1F0):
        raw[offset:offset+8] = ve.MINIMUM_TCB.to_bytes(8, "little")
    challenges = set()
    scratch = ve.tempfile.TemporaryDirectory

    def temporary(*, dir):
        assert dir == "/dev/shm"
        return scratch(dir=tmp_path)

    receipt = b"stock:authenticated:compatible\n"

    def run(cmd, data=None):
        if cmd[0] == "snpguest":
            assert cmd[:4] == ["snpguest", "report", "--vmpl", "0"]
            nonce = cmd[-1].read_bytes()
            assert len(nonce) == 64 and nonce.hex() not in challenges
            challenges.add(nonce.hex())
            raw[0x50:0x90] = nonce
            cmd[-2].write_bytes(raw)
            return b""
        assert not list(tmp_path.iterdir())
        assert cmd == ["/checker", "--stock", raw[0x50:0x90].hex()]
        assert data == raw and raw[10] == 2 and raw[9] == 0 and raw[8] == 0
        return receipt

    monkeypatch.setattr(ve.tempfile, "TemporaryDirectory", temporary)
    monkeypatch.setattr(ve, "execute", run)
    ve.stock("/checker")
    for receipt in (b"mindseed-turin-v1:verified\n", b"", b"stock:authenticated:ineligible\n"):
        with pytest.raises(ValueError, match="compatibility receipt"):
            ve.stock("/checker")
    raw[10] = 3
    with pytest.raises(ValueError, match="unverified:ineligible: guest policy"):
        ve.stock("/checker")
    assert not list(tmp_path.iterdir())


def test_guest_requests_same_vmpl_as_verifier(monkeypatch, tmp_path):
    commands = []

    def capture(cmd):
        commands.append(cmd)
        if cmd[0] == "nvidia-smi":
            return MODE.encode()
        if cmd[0] == "nvattest":
            return json.dumps({"result_code": 0, "evidences": [{}]*8}).encode()
        return b""

    monkeypatch.setattr(ve, "execute", capture)
    ve.collect(tmp_path / "guest", SESSION)
    assert commands[-1][:4] == ["snpguest", "report", "--vmpl", "0"]


def claim(i):
    row = {"ueid": str(i+1), "secboot": True, "dbgstat": "disabled", "measres": "success",
           "hwmodel": "GB110 A01 GSP BROM", "eat_nonce": SESSION, "x-nvidia-device-type": "gpu",
           "x-nvidia-gpu-driver-version": "595.112.13",
           "x-nvidia-gpu-claims-version": "4.0"}
    for family in ("attestation-report", "driver-rim", "vbios-rim"):
        row[f"x-nvidia-gpu-{family}-cert-chain"] = {
            "x-nvidia-cert-status": "valid", "x-nvidia-cert-ocsp-status": "good"}
        row[f"x-nvidia-gpu-{family}-signature-verified"] = True
    for key in ("arch-check", "attestation-report-cert-chain-fwid-match",
                "attestation-report-parsed", "attestation-report-nonce-match",
                "vbios-index-no-conflict", "vbios-rim-fetched", "driver-rim-fetched",
                "vbios-rim-version-match", "driver-rim-version-match",
                "vbios-rim-measurements-available", "driver-rim-measurements-available"):
        row["x-nvidia-gpu-" + key] = True
    return row


@pytest.mark.parametrize("change", [
    {"ueid": "1"}, {"eat_nonce": "0"*64}, {"dbgstat": "enabled"}, {"secboot": 1},
    {"measres": "not-run"}, {"hwmodel": "other"}, {"x-nvidia-gpu-driver-rim-cert-chain": {}},
    {"hwmodel": "GB100 A01 GSP BROM"}, {"hwmodel": "GB110 A01 GSP BROM extra"},
    {"x-nvidia-gpu-driver-version": "575.32"}, {"x-nvidia-gpu-driver-version": None},
    {"x-nvidia-gpu-vbios-rim-signature-verified": False}, {"x-nvidia-device-type": "switch"},
])
def test_every_gpu_must_pass(change):
    rows = [claim(i) for i in range(8)]
    ve.verify_claims(json.dumps({"result_code": 0, "claims": rows}), SESSION, "GB110")
    rows[-1].update(change)
    with pytest.raises(ValueError):
        ve.verify_claims(json.dumps({"result_code": 0, "claims": rows}), SESSION, "GB110")


def test_cpu_first_and_exact_bytes(monkeypatch, tmp_path):
    report = bytes(ve.REPORT_SIZE)
    (tmp_path / "snp.bin").write_bytes(report)
    source = tmp_path / "gpu.json"
    devices = [{"nonce": SESSION, "arch": "BLACKWELL", "certificate": f"cert{i}",
                "evidence": f"report{i}"} for i in range(8)]
    gpu = json.dumps({"result_code": 0, "evidences": devices}).encode()
    source.write_bytes(gpu)
    pins = {"measurement": "f" * 96, "checker": "/trusted/check", "minimum_tcb": 42,
            "model": "GB110"}

    def reject(cmd, data):
        assert data == report and cmd[0] == pins["checker"]
        assert cmd[1:] == [pins["measurement"], ve.report_data(SESSION, gpu).hex(), "42"]
        raise ValueError("CPU failed")

    monkeypatch.setattr(ve, "execute", reject)
    with pytest.raises(ValueError, match="CPU failed"):
        ve.verify(tmp_path, SESSION, **pins)
    monkeypatch.setattr(ve, "execute", lambda *args: b"")
    with pytest.raises(ValueError, match="missing Turin verification"):
        ve.verify(tmp_path, SESSION, **pins)

    def accept(cmd, data=None):
        if data is not None:
            source.write_bytes(b"changed")
            return b"mindseed-turin-v1:verified\n"
        assert cmd[:2] == ["nvattest", "attest"]
        assert cmd[cmd.index("--nonce")+1] == SESSION
        assert json.loads(cmd[cmd.index("--gpu-evidence-file")+1].read_bytes()) == devices
        return json.dumps({"result_code": 0, "claims": [claim(i) for i in range(8)]})

    monkeypatch.setattr(ve, "execute", accept)
    def reject_platform(signed):
        assert signed == report
        raise ValueError("platform denied")

    with pytest.raises(ValueError, match="platform denied"):
        ve.verify(tmp_path, SESSION, **pins, platform_check=reject_platform)
    source.write_bytes(gpu)
    ve.verify(tmp_path, SESSION, **pins)
    for invalid, error in [({"certificate": ""}, "incomplete"), ({"evidence": None}, "incomplete"),
                           ({"nonce": "c3"*32}, "unexpected"), ({"arch": "HOPPER"}, "unexpected")]:
        bad = [*devices[:-1], devices[-1] | invalid]
        source.write_bytes(json.dumps({"result_code": 0, "evidences": bad}).encode())
        with pytest.raises(ValueError, match=error):
            ve.verify(tmp_path, SESSION, **pins)
    with pytest.raises(ValueError, match="eight devices"):
        ve.parse_result('{"result_code":0,"claims":[]}', "claims")
