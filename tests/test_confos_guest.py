# SPDX-License-Identifier: Apache-2.0
import base64
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import confos_guest as guest


def test_fresh_report_data_covers_host_key_bytes():
    raw = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"x"*32
    key = base64.b64encode(raw).decode()
    answer = {"version": "confos/ssh-host-keys/v1", "ssh_host_keys": ["ssh-ed25519 " + key]}
    nonce = bytes(range(32))
    data, pin = guest.bound_key(answer, nonce)
    fields = (b"confos/ssh-host-keys/v1", nonce, raw)
    expected = hashlib.sha384(b"".join(len(v).to_bytes(4, "big")+v for v in fields))
    assert pin == key and data == expected.hexdigest() + "00"*16
    assert guest.bound_key(answer, nonce[::-1])[0] != data
    with pytest.raises(ValueError):
        guest.bound_key(dict(answer, ssh_host_keys=["ssh-rsa " + key]), nonce)
    with pytest.raises(ValueError):
        guest.bound_key(dict(answer, ssh_host_keys=answer["ssh_host_keys"] * 2), nonce)


def test_tdx_and_gpu_verdicts_are_both_mandatory():
    gpu = {"overall_ok": True, "nonce_binding_ok": True,
           "devices": [{"arch": "BLACKWELL", "ueid": "example"}]}
    attrs = {"debug": False}
    result = {"signature_valid": True, "collateral_verified": True, "report_data_match": True,
              "mrtd_match": True, "rtmr1_match": True, "rtmr2_match": True, "rtmr3_match": True,
              "tcb_status": {"tcb_status": "UpToDate"},
              "claims": {"platform_data": {"td_attributes_parsed": attrs}, "nvidia_gpu": gpu}}
    guest.require_claims(result)
    for obj, name, bad in ((result, "signature_valid", False), (result, "rtmr3_match", False),
                           (attrs, "debug", True), (result["tcb_status"], "tcb_status", "OutOfDate"),
                           (gpu, "overall_ok", False), (gpu, "nonce_binding_ok", 1),
                           (gpu, "devices", []), (gpu, "devices", gpu["devices"]*2),
                           (gpu["devices"][0], "arch", "HOPPER"), (gpu["devices"][0], "ueid", "")):
        original = obj[name]
        obj[name] = bad
        with pytest.raises(ValueError):
            guest.require_claims(result)
        obj[name] = original
