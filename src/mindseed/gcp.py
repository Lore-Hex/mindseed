# SPDX-License-Identifier: Apache-2.0
"""Private one-shot GCP test. No service configuration, IAM or image publication."""

import argparse
import json
import os
import re
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time

from . import pack, slot

ZONES = ("us-east5-a", "us-central1-a", "europe-west4-c")


def launch_args(project, zone, digest, name, key_hash, minutes=10):
    if (minutes not in (6, 10) or not re.fullmatch("[a-z][a-z0-9-]{4,28}[a-z0-9]", project)
            or zone not in ZONES
            or not pack.HEX.fullmatch(digest) or not pack.HEX.fullmatch(key_hash)
            or not re.fullmatch("mindseed-[a-f0-9]{24}", name)):
        raise ValueError("invalid GCP slot pins")
    region = zone.rsplit("-", 1)[0]
    ref = f"{region}-docker.pkg.dev/{project}/mindseed/ms-734k@sha256:{digest}"
    metadata = (f"tee-image-reference={ref},tee-install-gpu-driver=true,"
                f"tee-restart-policy=Never,tee-env-MINDSEED_KEY_SHA256={key_hash},"
                "block-project-ssh-keys=true")
    return [
        "gcloud", "compute", "instances", "create", name, f"--project={project}",
        f"--zone={zone}", "--machine-type=a3-highgpu-1g", "--provisioning-model=SPOT",
        "--confidential-compute-type=TDX", "--maintenance-policy=TERMINATE",
        "--shielded-secure-boot", "--image-project=confidential-space-images",
        "--image-family=confidential-space", "--no-restart-on-failure",
        f"--max-run-duration={minutes}m", "--instance-termination-action=DELETE",
        "--boot-disk-auto-delete", "--boot-disk-size=50GB", "--no-address",
        "--subnet=mindseed-slot", "--scopes=cloud-platform",
        f"--service-account=mindseed-slot@{project}.iam.gserviceaccount.com",
        f"--metadata={metadata}", "--format=json", "--quiet",
    ]


def wait_for_worker(tunnel, port, deadline):
    # The readiness probe never sends a credential or a training request.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    last_update = 0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now - last_update >= 30:
            print(f"Waiting for private TLS listener ({int(deadline - now)}s left)",
                  file=sys.stderr, flush=True)
            last_update = now
        if tunnel.poll() is not None:
            raise RuntimeError("IAP tunnel stopped")
        try:
            with (socket.create_connection(("127.0.0.1", port), timeout=4) as raw,
                  ctx.wrap_socket(raw)):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError("worker did not start before the readiness deadline")


def once(args):
    key = os.environ.pop("MINDSEED_API_KEY", "")
    name = "mindseed-" + secrets.token_hex(12)
    if not args.launch_one_spot:
        return {"dry_run": True, "command": launch_args(
            args.project, args.zone, args.image_sha256, name, "0" * 64, args.minutes)}
    if not pack.HEX.fullmatch(key):
        raise ValueError("set a fresh 32-byte hex MINDSEED_API_KEY first")
    create = launch_args(args.project, args.zone, args.image_sha256, name,
                         pack.digest(key.encode()), args.minutes)
    flags = [f"--project={args.project}", f"--zone={args.zone}", "--quiet"]
    started = time.monotonic()
    print(f"One Spot VM: {name} in {args.zone}. Do not retry an uncertain launch.",
          file=sys.stderr, flush=True)
    # Never delete a preexisting instance if create failed. On an ambiguous
    # response the server-side deletion timer remains in force.
    created = subprocess.check_output(create, timeout=300)
    try:
        vm, = json.loads(created)
        instance = str(vm["id"])
        if vm["name"] != name or not instance.isdigit():
            raise ValueError("unexpected instance identity")
        pins = {"instance": instance, "image": args.image_sha256, "project": args.project}
        command = ["gcloud", "compute", "start-iap-tunnel", name, "8443",
                   f"--local-host-port=127.0.0.1:{args.port}", "--iap-tunnel-disable-connection-check",
                   *flags]
        # IAP emits a traceback for every probe before the guest starts
        # listening. Keep a private diagnostic tail, not a blocking PIPE.
        with tempfile.TemporaryFile() as errors:
            tunnel = subprocess.Popen(command, stderr=errors)
            ready = None
            try:
                wait_for_worker(tunnel, args.port, started + min(360, args.minutes * 60 - 85))
                ready = round(time.monotonic() - started, 3)
                print(f"Listener ready after {ready}s; checking attestation.",
                      file=sys.stderr, flush=True)
                result = slot.request(args.port, key, pins=pins)
                result["provision_to_tls_seconds"] = ready
                result["provision_through_download_seconds"] = round(time.monotonic() - started, 3)
                return result
            finally:
                tunnel.terminate()
                try:
                    tunnel.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    tunnel.kill()
                    tunnel.wait()
                if ready is None and sys.exc_info()[0] is not None:
                    errors.seek(max(0, errors.tell() - 1200))
                    print(errors.read().decode(errors="replace"), file=sys.stderr)
    finally:
        subprocess.run(["gcloud", "compute", "instances", "delete", name, *flags],
                       check=True, timeout=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--zone", choices=ZONES, default=ZONES[0])
    parser.add_argument("--image-sha256", required=True)
    parser.add_argument("--port", type=int, default=18443)
    parser.add_argument("--minutes", type=int, choices=(6, 10), default=10,
                        help="GCE hard stop including guest boot time")
    parser.add_argument("--launch-one-spot", action="store_true",
                        help="billable: one Spot VM, one job, then delete")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("invalid local port")
    print(json.dumps(once(args), indent=2))


if __name__ == "__main__":
    main()
