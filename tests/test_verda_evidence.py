# SPDX-License-Identifier: Apache-2.0
"""Offline policy tests. Synthetic claims are not hardware verification."""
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
           "hwmodel": "test", "eat_nonce": SESSION, "x-nvidia-device-type": "gpu",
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
    {"x-nvidia-gpu-vbios-rim-signature-verified": False}, {"x-nvidia-device-type": "switch"},
])
def test_every_gpu_must_pass(change):
    rows = [claim(i) for i in range(8)]
    ve.verify_claims(json.dumps({"result_code": 0, "claims": rows}), SESSION, "test")
    rows[-1].update(change)
    with pytest.raises(ValueError):
        ve.verify_claims(json.dumps({"result_code": 0, "claims": rows}), SESSION, "test")


def test_cpu_first_and_exact_bytes(monkeypatch, tmp_path):
    report = bytes(ve.REPORT_SIZE)
    (tmp_path / "snp.bin").write_bytes(report)
    source = tmp_path / "gpu.json"
    gpu = json.dumps({"result_code": 0,
                      "evidences": [{"nonce": SESSION, "arch": "BLACKWELL"}]*8}).encode()
    source.write_bytes(gpu)
    pins = {"measurement": "f" * 96, "checker": "/trusted/check", "minimum_tcb": 42,
            "model": "test"}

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
        assert cmd[cmd.index("--gpu-evidence-file")+1].read_bytes() == gpu
        return json.dumps({"result_code": 0, "claims": [claim(i) for i in range(8)]})

    monkeypatch.setattr(ve, "execute", accept)
    def reject_platform(signed):
        assert signed == report
        raise ValueError("platform denied")

    with pytest.raises(ValueError, match="platform denied"):
        ve.verify(tmp_path, SESSION, **pins, platform_check=reject_platform)
    source.write_bytes(gpu)
    ve.verify(tmp_path, SESSION, **pins)
    with pytest.raises(ValueError, match="eight devices"):
        ve.parse_result('{"result_code":0,"claims":[]}', "claims")
