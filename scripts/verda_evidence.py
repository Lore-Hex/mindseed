# SPDX-License-Identifier: Apache-2.0
"""Verda evidence preflight. No provisioning, ReadyState change or data release."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

DOMAIN = b"mindseed/verda/b300/v1\0"
LIMIT = 4 * 1024**2
REPORT_SIZE = 1184


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, limit):
    with path.open("rb") as f:
        data = f.read(limit + 1)
    check(0 < len(data) <= limit, "invalid evidence length")
    return data


def execute(command, data=b""):
    # Only trusted local executables. Never pass the operator's API keys to them.
    try:
        result = subprocess.run(command, input=data, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, check=True, timeout=60,
                                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"{Path(command[0]).name} failed") from exc
    check(len(result.stdout) <= LIMIT, "excessive verifier output")
    return result.stdout


def nonce(challenge, leaf_sha256):
    for value in (challenge, leaf_sha256):
        check(re.fullmatch("[a-f0-9]{64}", value) and int(value, 16), "invalid session binding")
    return hashlib.sha256(DOMAIN + bytes.fromhex(challenge + leaf_sha256)).hexdigest()


def report_data(session, gpu_json):
    return hashlib.sha512(DOMAIN + bytes.fromhex(session) + gpu_json).digest()


def check_mode(output, *, ready=False):
    # Only meaningful when collected by the trusted, measured guest.
    for field, expected in (("CC State", "ON"), ("Multi-GPU Mode", "None"),
                            ("CPU CC Capabilities", "AMD SEV-SNP"),
                            ("CC GPUs Ready State", "Ready" if ready else "Not Ready")):
        values = re.findall(rf"^[ \t]*{field}[ \t]*:[ \t]*(.*?)[ \t]*$", output,
                            flags=re.MULTILINE)
        check(values == [expected], f"unsupported {field}")


def parse_result(raw, field):
    result = json.loads(raw)
    check(isinstance(result, dict) and type(result.get("result_code")) is int
          and result["result_code"] == 0, "NVIDIA tool error")
    items = result.get(field)
    check(isinstance(items, list) and len(items) == 8 and all(isinstance(i, dict) for i in items),
          "expected exactly eight devices")
    return items


def collect(folder, session):
    check_mode(execute(["nvidia-smi", "conf-compute", "-q"]).decode("ascii"))
    raw = execute(["nvattest", "collect-evidence", "--device", "gpu",
                   "--nonce", session, "--format", "json"])
    parse_result(raw, "evidences")
    folder.mkdir(mode=0o700)
    (folder / "gpu.json").write_bytes(raw)
    binding = folder / "report-data.bin"
    binding.write_bytes(report_data(session, raw))
    execute(["snpguest", "report", "--vmpl", "0", folder / "snp.bin", binding])


def verify_claims(raw, session, model):
    devices = set()
    for claim in parse_result(raw, "claims"):
        uid = claim.get("ueid")
        check(isinstance(uid, str) and re.fullmatch("[1-9][0-9]*", uid)
              and uid not in devices, "invalid or duplicate GPU identity")
        devices.add(uid)
        check(claim.get("eat_nonce") == session and claim.get("hwmodel") == model
              and claim.get("secboot") is True and claim.get("dbgstat") == "disabled"
              and claim.get("measres") == "success" and claim.get("x-nvidia-device-type") == "gpu"
              and claim.get("x-nvidia-gpu-claims-version") == "4.0", "GPU identity or policy")
        for family in ("attestation-report", "driver-rim", "vbios-rim"):
            chain = claim.get(f"x-nvidia-gpu-{family}-cert-chain")
            check(isinstance(chain, dict) and chain.get("x-nvidia-cert-status") == "valid"
                  and chain.get("x-nvidia-cert-ocsp-status") == "good", "GPU certificate")
        for key in ("arch-check", "attestation-report-cert-chain-fwid-match",
                    "attestation-report-parsed", "attestation-report-nonce-match",
                    "attestation-report-signature-verified", "vbios-index-no-conflict",
                    *(f"{kind}-rim-{field}" for kind in ("driver", "vbios")
                      for field in ("fetched", "measurements-available", "signature-verified",
                                    "version-match"))):
            check(claim.get("x-nvidia-gpu-" + key) is True, "GPU " + key)
        for kind in ("measurement", "opaque-data"):
            check(claim.get(f"x-nvidia-mismatch-{kind}-records") in (None, []),
                  "mismatched GPU measurements")


def verify(folder, session, *, measurement, minimum_tcb, model, checker, nv_image=None,
           platform_check=None):
    # All reference values are operator inputs, never supplied by the worker.
    check(re.fullmatch("[a-f0-9]{96}", measurement) and int(measurement, 16),
          "missing trusted launch measurement")
    check(0 < minimum_tcb < 2**64 and model.strip(), "missing TCB or GPU reference")
    report = read(folder / "snp.bin", REPORT_SIZE)
    check(len(report) == REPORT_SIZE, "expected raw SNP report")
    gpu_json = read(folder / "gpu.json", LIMIT)
    expected = report_data(session, gpu_json).hex()
    execute([checker, "-in=-", "-inform=bin", "-quiet", "-product=Turin", "-vmpl=0",
             "-check_crl=true", "-provisional=false", "-timeout=35s",
             "-guest_policy=0x20000", f"-minimum_tcb={minimum_tcb}",
             f"-minimum_launch_tcb={minimum_tcb}", f"-measurement={measurement}",
             f"-report_data={expected}"], report)
    if platform_check is not None:
        platform_check(report)
    for device in parse_result(gpu_json, "evidences"):
        check(device.get("nonce") == session and device.get("arch") == "BLACKWELL",
              "unexpected GPU evidence")
    # Verify the exact bound bytes, not a mutable file or claims from the peer.
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "gpu.json"
        source.write_bytes(gpu_json)
        cmd = ["nvattest", "attest", "--device", "gpu", "--verifier", "local",
               "--gpu-evidence-source", "file", "--gpu-evidence-file",
               source if nv_image is None else "/gpu.json", "--nonce", session, "--format", "json"]
        if nv_image is None:
            claims = execute(cmd)
        else:
            claims = linux_appraisal(nv_image, source, cmd)
    verify_claims(claims, session, model)


def linux_appraisal(image, source, cmd):
    """Use the reviewed local Linux image on a Mac. No host credentials in the container."""
    check(re.fullmatch("sha256:[0-9a-f]{64}", image), "missing NVIDIA verifier image pin")
    with tempfile.TemporaryDirectory() as dummy:
        # Docker Desktop only shares operator-owned temporary paths. Mount one file read-only.
        command = ["docker", "run", "--rm", "--pull=never", "--platform=linux/amd64",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
                   "--memory=1g", "--pids-limit=64", "--tmpfs=/tmp:rw,nosuid,nodev,size=32m",
                   "--mount", f"type=bind,source={source.resolve()},target=/gpu.json,readonly",
                   image, "timeout", "55", *cmd]
        env = {"PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(Path.home()),
               "DOCKER_CONFIG": dummy, "LANG": "C"}
        if "DOCKER_HOST" in os.environ:
            check(os.environ["DOCKER_HOST"].startswith("unix://"), "Docker must be local")
            env["DOCKER_HOST"] = os.environ["DOCKER_HOST"]
        try:
            proc = subprocess.run(command, env=env, check=True, capture_output=True, timeout=65)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("local NVIDIA verifier failed") from exc
        check(len(proc.stdout) <= LIMIT, "excessive verifier output")
        return proc.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    guest = actions.add_parser("collect")
    client = actions.add_parser("verify")
    for sub in (guest, client):
        sub.add_argument("folder", type=Path)
        sub.add_argument("--challenge", required=True)
        sub.add_argument("--leaf-sha256", required=True)
    client.add_argument("--measurement", required=True)
    client.add_argument("--minimum-tcb", type=lambda x: int(x, 0), required=True)
    client.add_argument("--gpu-hwmodel", required=True)
    client.add_argument("--checker", type=Path, required=True)
    args = p.parse_args()
    session = nonce(args.challenge, args.leaf_sha256)
    if args.action == "collect":
        collect(args.folder, session)
    else:
        verify(args.folder, session, measurement=args.measurement, minimum_tcb=args.minimum_tcb,
               model=args.gpu_hwmodel, checker=args.checker.resolve(strict=True))
        print("SNP and eight GPU evidence checks passed; no channel or job authorized.")


if __name__ == "__main__":
    main()
