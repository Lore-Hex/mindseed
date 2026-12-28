# Verda: isolated, two-model benchmark

The experimental eight-device worker is separate from the hosted GCP pilot.
It only accepts its operator and a fixed pair of jobs. There is no prompt,
shell, arbitrary job, custom dataset or ticket endpoint. The scripts create
no rental. Do not treat the first machine's report as a trusted reference.

**Hardware qualification blocked.** Do not rent for training using this recipe yet.
The first stock-host test did not verify a signature. The pinned Google checker
uses the wrong TCB layout when requesting Turin VCEKs
([upstream issue](https://github.com/google/go-sev-guest/issues/153)).
The preflight can reject a report locally but cannot authenticate it. Require a
Turin-capable verifier with chain, revocation, chip ID and TCB checks tested on
trusted fixtures before retrying. The guest also rejects the observed NVLE mode;
qualify encrypted interconnect readiness on eight B300s before enabling that mode.
Do not waive the platform floors, substitute PPCIE or accept a stock OS measurement.

## Prepare a private boot image

Use the [paired mix](education.md#ms-50m-and-ms-100m-public-benchmark) under
`.local/ms-50m-1b`, and the pinned local kernels. Use a fresh checkout
and a fresh operator directory per experiment. Keep the private key and
all build layers off public registries, out of Git and off the USB drive.

```sh
.venv/bin/python -I -B verda/client.py keypair
docker buildx build --platform=linux/amd64 -f verda/Dockerfile --target drivers --load -t mindseed-verda:drivers .
.venv/bin/python -I -B verda/boot_test.py
docker buildx build --platform=linux/amd64 -f verda/Dockerfile --target boot --output=type=local,dest=.local/verda-boot .
```

The emulator test boots the real early boot code and a small inert filesystem
on an isolated virtual machine. Its second boot must reject a changed disk
before it runs the payload. This does not test SNP, GPU hardware or networking.

The private Cloud Build recipe instead rebuilds the token streams from the
three existing text caches using `rebuild_mix.py`. The mix root, tokenizer,
all three streams and held-out data must match the local recipe. Run
`.venv/bin/python -I -B verda/stage.py` for a new staging path. It uses
committed source at HEAD, the public operator certificate, the small
public recipe inputs and the pinned kernel only. Inspect this path before
submission. Never submit the working tree or the operator key.

## Trust boundaries

1. Build off the rental host. [Verda measured boot](https://docs.verda.com/confidential-computing/amd-sev-snp/)
   covers OVMF, kernel, initramfs and kernel command line, not an arbitrary
   startup script or the root filesystem. The measured `verda/init`
   copies the bounded SquashFS payload to guest RAM before hashing it.
   Only the checked copy is mounted read-only. This binds the operator's
   public certificate, worker, driver, tools, kernels, and the public corpus.
   The disk itself is not encrypted. It must never contain secrets or weights.
   [Encrypted boot](https://docs.verda.com/confidential-computing/booting-an-encrypted-custom-os/)
   alone is not workload integrity.
2. Independently calculate the launch measurement for the exact CPU count
   and boot inputs. Review the AMD platform and launch TCB floors and
   expected GPU model against trusted vendor references. Keep policy
   outside the guest. Require an authenticated path between all devices;
   [PPCIE](https://docs.nvidia.com/attestation/attestation-client-tools-ppcie-sdk-cpp/latest/ppcie_introduction.html)
   can carry plaintext between GPUs. The preflight refuses that mode.
3. The guest owns its ephemeral TLS key, requires the benchmark client
   certificate and binds the hardware evidence to the same socket. The
   client uses a fresh return public key as its challenge. It must finish
   appraisal before the guest sets ReadyState. The only measurements
   accepted come from the independently built artifacts, not the guest.

## Operator protocol

Obtain the OVMF file linked from the Verda measured-boot documentation.
The client pins its digest and uses the [vendor's virtual CPU and command
line](https://docs.verda.com/assets/confidential_compute/encrypted_env_sample.txt)
with 240 virtual CPUs. A Linux host can run nvattest directly;
on a Mac pass `--nv-image` with the reviewed full image ID of the local
drivers build. Only the GPU evidence file is mounted in that verifier.

The benchmark client accepts **only** physical Turin C1 (CPUID 00b00f21)
and eight [GB110 chips](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html).
The measured guest also checks that the device names are B300. The physical
CPU revision is independent of the virtual CPU used in launch measurement.
Starting from the [CCF Turin baseline](https://ccf.dev/main/operations/platforms/snp.html),
the client requires SNP SPL 8 and bit 12 at launch and appraisal
([AMD-SB-3059](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-3059.html)).
Microcode SPL 0x76 is a conservative local floor for C1 based on patch
0x0B002176 in [AMD-SB-3061](https://www.amd.com/en/resources/product-security/bulletin/AMD-SB-3061.html),
not a claim about Verda's installed firmware. TCB floors apply component by
component. The client cannot override them from a command-line flag.
Other platforms require a separate policy review.

```sh
uvx --from sev-snp-measure==0.0.13 sev-snp-measure --help
PY=.venv/bin/python
PIN=$("$PY" -I -B verda/client.py measure .local/verda-boot "$OVMF")
"$PY" -I -B verda/client.py receive "$IP" --measurement "$PIN" \
  --checker "$CHECK" \
  --nv-image "$LOCAL_VERIFIER_ID" --output "$HOME/.mindseed/cache/$RUN_ID"
"$PY" -I -B verda/evaluate.py "$HOME/.mindseed/cache/$RUN_ID" --llama-dir "$MINDSEED_LLAMA_DIR"
```

The models are created from scratch sequentially. Each uses 1B targets.
Only a sealed model and receipt are returned, and the client checks the
recipe, parameter and target counts, length and digest before acknowledgement.
The local GGUFs are plaintext in a private directory. The greedy probes
never execute generated code. Prefix hits on these 12 public examples do
not measure general reasoning or guarantee novel answers.

Record the original provider launch time and the terminal deletion event
separately. Client timers start at connection, not rental. The second
model shares a boot with the first. A [shutdown is still billable](https://docs.verda.com/instances/shutdown-and-delete/);
the operator must delete the rental and verify disk cleanup on every exit.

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

The diagnostic commands do not enable GPUs. No successful hardware run is
implied by the test suite, which uses simulated claims. A diagnostic CLI
success is not an authorization to substitute that channel for mTLS.
