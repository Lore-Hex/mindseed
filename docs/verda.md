# Verda: evidence preflight, not a hosted backend

The eight-device benchmark is not connected to the hosted API. No Verda
launch measurement, platform TCB floor or B300 hardware identifier has
been approved. Do not use the first machine's report as the reference.

## What must be built first

1. Build a trusted OS off the rental host. [Verda measured boot](https://docs.verda.com/confidential-computing/amd-sev-snp/)
   covers OVMF, kernel, initramfs and kernel command line, not an arbitrary
   startup script or the root filesystem. Have the measured initramfs
   enforce an immutable authenticated root (for example dm-verity with
   the root hash in the initramfs). Include the worker, GPU tools, driver,
   CUDA libraries, benchmark source and pinned kernels. Do not allow
   mutable login keys, metadata scripts or writable executable overlays.
   [Encrypted boot](https://docs.verda.com/confidential-computing/booting-an-encrypted-custom-os/)
   alone is not workload integrity.
2. Independently calculate the launch measurement for the exact CPU count
   and boot inputs. Review the AMD platform and launch TCB floors and
   expected GPU model against trusted vendor references. Keep policy
   outside the guest. Require an authenticated path between all devices;
   [PPCIE](https://docs.nvidia.com/attestation/attestation-client-tools-ppcie-sdk-cpp/latest/ppcie_introduction.html)
   can carry plaintext between GPUs. The preflight refuses that mode.
3. Measure a launcher that owns its ephemeral TLS key, collects evidence
   for that certificate, keeps GPUs not ready until verifier approval and
   executes only the reviewed job. Never accept a client-supplied leaf
   fingerprint on the worker. The diagnostic CLI below does not provide
   this launcher, prove key possession or authorize a channel.

## Diagnostic protocol

Use only locally reviewed and pinned tools in a trusted Linux installation:
[snpguest](https://github.com/virtee/snpguest) in the guest,
[Google check](https://github.com/google/go-sev-guest/tree/v0.15.0/tools/check)
on the verifier, and [nvattest](https://docs.nvidia.com/attestation/nv-attestation-sdk-cpp/latest/sdk-cli/command-reference.html)
with the v4 GPU claims schema. No vendor programs ship on the drive.

* The relying party generates a new random 32-byte challenge on every
  connection. Each party separately computes the SHA-256 of the worker's
  DER leaf. Use lowercase hex. Discard evidence on disconnect or timeout.
* The guest's `scripts/verda_evidence.py collect` checks the reported CC mode
  and collects the GPU reports using a nonce bound to both values. The AMD
  report binds the same session and the exact GPU document bytes.
* Transfer only `snp.bin` and `gpu.json` to a private scratch directory.
  The verifier checks the raw report against AMD certificates, revocation,
  VMPL 0, a restrictive guest policy and both TCB floors. It verifies the
  same GPU bytes using NVIDIA's local verifier, not remote claims supplied
  by the worker. Require eight distinct devices with matching nonces, secure
  boot, debug disabled, validated measurements and good certificate status.
  Vendor collateral lookups require network access. Never publish reports.

```sh
# Guest, before GPU readiness. Directory must not exist.
python3 -I -B scripts/verda_evidence.py collect "$SCRATCH" \
  --challenge "$CHALLENGE" --leaf-sha256 "$GUEST_CERT_SHA256"

# Separate trusted verifier. References below must come from local policy.
go install github.com/google/go-sev-guest/tools/check@v0.15.0
python3 -I -B scripts/verda_evidence.py verify "$COPY" --checker "$HOME/go/bin/check" \
  --challenge "$CHALLENGE" --leaf-sha256 "$OBSERVED_CERT_SHA256" \
  --measurement "$LAUNCH_SHA384" --minimum-tcb "$MIN_TCB" --gpu-hwmodel "$GPU_HW_MODEL"
```

No successful hardware run is claimed. The test suite uses simulated claims.
Neither a CLI success nor GPU availability is enough to enable training.
Qualify the measured launcher, encrypted interconnect and shutdown controls
before booking a timed run. Measure admission through usable local weights
and compare against provider billing, not just the benchmark's training loop.
