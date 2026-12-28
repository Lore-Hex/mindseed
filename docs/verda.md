# Verda: isolated MS-50M benchmark

The experimental eight-device worker is separate from the hosted GCP pilot.
It only accepts its operator and one fixed MS-50M job. There is no prompt,
shell, arbitrary job, custom dataset or ticket endpoint. The scripts create
no rental. Do not treat the first machine's report as a trusted reference.

**Hardware qualification pending.** Do not infer platform eligibility from the
Spot SKU. Require a patched host, guest policy 0x20000 (no SMT permission),
and a new measured image with the NVLE checks. No stock OS or SSH session
can authorize training. Do not waive the platform floors or substitute PPCIE.

## Operator verifier

Do not use the [old Go checker](https://github.com/google/go-sev-guest/issues/153)
for Turin. Build the operator-only Rust helper with Rust 1.94.1 or newer and
`/usr/bin/curl`. The USB client is still Python. The helper uses the pinned
pre-release [stogas-sev-snp](https://github.com/StogasAI/stogas) implementation
for the Family 1Ah TCB layout, 8-byte chip ID, AMD chain, CRL, report signature
and policy. Only certificate and CRL lookups go to AMD, not raw reports.

```sh
sh verda/turin/test.sh
MINDSEED_TEST_LIVE_KDS=1 sh verda/turin/test.sh
cargo build --locked --release --manifest-path verda/turin/Cargo.toml
CHECK="$PWD/verda/turin/target/release/mindseed-turin"
```

The first command checks a hash-pinned public Project Oak Turin report and
historical CRL. The second also checks the live AMD service with that public
sample. Both require rejection of the old sample by the benchmark policy.
The historical clock and fixture policy only exist in test builds.

## Provider preflight

Before renting anything, ask the provider to check an existing isolated
Linux test guest with the intended guest policy. Build the locked checker
above, review the source, and use a trusted `snpguest` with VMPL 0 access:

```sh
python3 -I -B scripts/verda_evidence.py stock --checker "$CHECK"
```

No Mindseed account, GPU activation, operator key or training data is needed.
The probe generates a fresh 64-byte nonce and uses private RAM-backed scratch.
It checks the CPU policy locally before the checker contacts AMD for collateral.
Only exit 0 with `stock:authenticated:compatible` is a candidate placement.
An unverified rejection, missing evidence or failed certificate lookup stops
the run. Share only the status line and placement, never a raw report.

This checks the CPU, not the boot measurement or GPUs. Even a compatible
diagnostic result cannot authorize training. Verify all evidence independently
on the actual measured guest. Never put SSH in that image or reuse a nonce.

## Prepare a private boot image

Use the [1B-target mix](education.md#ms-50m-and-ms-100m-public-benchmark) under
`.local/ms-50m-1b`, and rebuild the pinned kernels. Use a fresh checkout
and a dedicated operator issuer for this image. Keep the private key and
all build layers off public registries, out of Git and off the USB drive.

```sh
docker buildx build --platform=linux/amd64 --output=type=local,dest=.local/kernels kernels
.venv/bin/python -I -B verda/client.py keypair
.venv/bin/python -I -B verda/client.py check-operator
docker buildx build --platform=linux/amd64 -f verda/Dockerfile --target drivers --load -t mindseed-verda:drivers .
.venv/bin/python -I -B verda/boot_test.py
docker buildx build --platform=linux/amd64 -f verda/Dockerfile --target boot --output=type=local,dest=.local/verda-boot .
.venv/bin/python -I -B verda/boot_test.py --preloaded .local/verda-boot .local/verda-issuer/issuer.crt --boot-without-snp
```

The builder partitions the Education shuffle into eight files **before**
renting hardware. The measured guest contains those files instead of the
three original token streams. Each worker hashes its own partition against
the pinned list and the group checks the exact target count for every step.
There is no download or fallback if a partition is damaged or absent.
The disk contains exactly two SM103 modules: the original loss and fused Q/K
normalization plus rotary embeddings. The build and offline disk check verify
their digests. On the actual GPUs, each rank checks the kernels against
PyTorch and compares the captured decoder gradients before taking any
optimizer step. An unsupported device, bad digest or failed comparison stops
the job. There is no fallback to the original Q/K path for training.
The guest and operator require the partition flag and both kernel hashes
in the sealed receipt.

The first emulator test boots the real early boot code and a small inert filesystem
on an isolated virtual machine. Its second boot must reject a changed disk
before it runs the payload. The final command reads back the real disk,
checks the measured root, worker, public issuer certificate, both kernels and
all 1B targets. It needs about 2 GB of temporary disk. The optional
`--boot-without-snp` uses 9 GiB of RAM, an isolated QEMU network, a synthetic
configuration ISO and one loopback port. The local operator uses the issuer
beside the supplied certificate. Nothing mounts the key in the guest. The
worker must configure networking, authenticate the operator, report `boot:sev`
and power off without SEV hardware. This does not qualify a host.

### Boot and input staging measurements

These are local measurements, **not** a timed confidential training run:

* The operator hashes the disk and its root partition from one read of each
  byte. On a 5,369,757,696-byte image on the Mac, median verification time
  went from 4.09 to 2.44 seconds (three runs each, alternating order).
  This happens before ordering the rental.
* The measured initramfs uses up to four readers for disjoint ranges of
  the root partition. With four emulated x86 CPUs, copying a 518 MiB test
  root to RAM averaged 2.43 seconds versus 4.05 seconds with a single
  reader (two passes each in opposite order, guest caches dropped).
  This times the copy only. The complete private copy is still verified
  before mounting. Real Verda storage and confidential VM overhead can differ.
* Neon's compact input staging keeps one int16 stream per rank and only
  stores padding masks for partial batches. The model and loss still receive
  int64 inputs and labels. All 61,040 rank-batches matched the original
  inputs and masked labels on CPU for the full Education mix. Input and
  mask storage across eight ranks fell from 17.01 to 2.00 GB, excluding
  unchanged graph buffers. On the Mac, preparing and copying all 7,630
  batches of rank 7 took 54 ms versus 224 ms (median of three runs each,
  two PyTorch CPU threads). This excludes loading, device transfer and
  training. Recheck throughput on hardware before claiming a GPU speedup.

### Boot diagnostics

The v6 image starts the operator-only listener before loading SEV and GPU
modules. After mTLS it can return a fixed failure code instead of an SNP
report: `boot:sev`, `boot:nvidia`, `boot:uvm`, `boot:devices`, `boot:inventory`
or `boot:evidence`. These stop the session before ReadyState changes.
No stage label proves identity, health or a successful attestation.

`boot:devices` means NVIDIA device setup failed **before** evidence collection.
The minimal guest runs no udev. It creates `/dev/char` for the helper's device
links and requests the control node (minor 255), GPU minors 0 through 7 and
both UVM nodes (`-u -c 0`). The guest checks all eleven character devices
before inventory. A successful module load alone is not sufficient.

Older images report only `boot:inventory`. Rebuilt images distinguish
`boot:smi-exec`, `boot:smi-timeout`, documented
[nvidia-smi exit codes](https://docs.nvidia.com/deploy/nvidia-smi/index.html#return-value)
as `boot:smi-<code>`, and `boot:smi-other`. Successful commands with invalid
output stop at `boot:gpu-count`, `boot:gpu-name`, `boot:gpu-uuid`, or
`boot:gpu-duplicate`. No driver output or device identifier is sent.

Before accepting connections the guest prints fixed stages to the serial
console. For operators without console access, a dedicated 50 GiB staging
volume can opt in to one last-stage record. Reserve two unused 4 KiB blocks
at byte offset 6 GiB, **outside the entire raw image**. Only on that dedicated
volume, provision the first with ASCII `mindseed-boot-status-v1` padded to
4 KiB with zeros, and clear the second before a run. The guest checks the
marker and writes only a fixed `mindseed-boot:<stage>` line padded with zeros
to the second block. Read offline after detaching. No command output, user
input, key, evidence or model goes there. A stale or forged value cannot
authorize anything. Unmarked disks receive no status writes.

On a newly built guest the listener binds the configured IPv4 address only.
At startup the guest resolves its configured next hop with up to three
ordinary ARP requests. `listening-late` means the listener bound at least
230 seconds after the guest monotonic clock started, not after the provider
order. A `-no-reply` suffix means the gateway did not answer that check.
Neither an answer nor the local bind proves that the operator can reach the
VM. The check precedes mTLS and cannot authorize GPU use. Rebuild, remeasure
and requalify the image to use these markers.

On 2026-12-28 in FIN-03 the staged confidential image timed out before
TLS on 92 two-second attempts over 230 seconds. A separate stock B300 in
the same location accepted a connection from the same Mac to the same port
in 275 ms. After restoring the normal ten-second per-connect budget, a new
confidential VM still timed out on 29 attempts in 300 seconds. Neither VM
returned a report. This isolates the failure to reaching the worker before
TLS, not SNP or NVIDIA report verification. It does not distinguish a guest
configuration error, slow boot or a provider network problem. The new
gateway diagnostic was not in either image. Obtain serial boot timing,
configuration media and virtual NIC forwarding evidence for those
placements before another paid trial.

### Automatic operator rotation

Run `keypair` **once**, not before each rental. It refuses to overwrite an
existing directory. Each image since v5 pins one public, client-auth-only issuer for
one year. No end-user credentials, signing keys or system trust roots are
used to authenticate the operator. The issuer cannot delegate to another CA.
Keep `issuer.key` on the trusted operator machine with owner-only access.
To isolate it from the build directory, use `keypair --operator-dir DIR`,
copy **only** `DIR/issuer.crt` to `.local/verda-issuer/issuer.crt` in the clean
build tree, and pass `--operator-dir DIR` to `check-operator` and `receive`.

Each `receive` generates a new key and one-hour client certificate locally,
loads them into a fresh TLS context and deletes the temporary PEM before
connecting. Five minutes of backdating allow clock skew. The guest checks
the direct signature, usage and lifetime and requires at least 20 minutes
remaining. This does not extend the issuer lifetime. A previously issued
credential remains usable until the slot cutoff; rotation is not revocation.

Record `issuer_sha256` (SHA-256 of the DER certificate) alongside the trusted
launch measurement when building the image. Before spending money, run:

```sh
.venv/bin/python -I -B verda/client.py check-operator --expect-issuer "$ISSUER_SHA256"
```

This exercises issuance offline. Two calls should have different client
fingerprints and the same issuer. No boot disk bytes or measurements change.
If the issuer expires, is lost, or might be compromised, stop using that
image. Use a new issuer, rebuild and verify the replacement and retire the
old measurement. There is no online revocation service.

The v4 disk pinned a two-day self-signed leaf. It requires a one-time image
update; v5 will not authorize v4. For a staged disk, use a verified local
copy of the previous image as the basis for a delta transfer. Reconstruct
the replacement on scratch storage, check its full SHA-256 before installing
and again after reading back the unmounted disk, then derive a new launch pin
from the trusted **local** build. Never send the signing key to the staging VM.

The private Cloud Build recipe instead rebuilds the token streams from the
three existing text caches using `rebuild_mix.py`. The mix root, tokenizer,
all three streams and held-out data must match the local recipe. Run
`.venv/bin/python -I -B verda/stage.py` for a new staging path. It uses
committed source at HEAD, the public issuer certificate, the small
public recipe inputs and the pinned kernels only. Inspect this path before
submission. Never submit the working tree or the operator key.

## Trust boundaries

1. Build off the rental host. [Verda measured boot](https://docs.verda.com/confidential-computing/amd-sev-snp/)
   covers OVMF, kernel, initramfs and kernel command line, not an arbitrary
   startup script or the root filesystem. The measured `verda/init`
   copies the bounded SquashFS payload to guest RAM before hashing it.
   Only the checked copy is mounted read-only. This binds the operator's
   public issuer, worker, driver, tools, kernels, and the public corpus.
   The disk itself is not encrypted. It must never contain secrets or weights.
   [Encrypted boot](https://docs.verda.com/confidential-computing/booting-an-encrypted-custom-os/)
   alone is not workload integrity.
2. Independently calculate the launch measurement for the exact CPU count
   and boot inputs. Review the AMD platform and launch TCB floors and
   expected GPU model against trusted vendor references. Keep policy
   outside the guest. Require an authenticated path between all devices;
   [PPCIE](https://docs.nvidia.com/attestation/attestation-client-tools-ppcie-sdk-cpp/latest/ppcie_introduction.html)
   can carry plaintext between GPUs. The preflight accepts only NVLE.
   On the pinned R595 driver, before activation and again before each job
   and delivery, check CC readiness, the same eight GPU UUIDs, per-device
   [NVLink encryption](https://docs.nvidia.com/deploy/nvidia-smi/) and all
   [18 active links per GPU](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/).
   These are runtime checks in the measured guest, not additional AMD or
   NVIDIA signed claims. Missing status is a failure, not a reason to use
   plaintext links. Reset ReadyState on exit, including partial activation.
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
Require driver `595.112.13` and an exact `GB110` or `GB110 A01 GSP BROM`
identity. The [SDK](https://github.com/NVIDIA/attestation-sdk/blob/da4949b4cd8e9ab95a27fced2eb08163877786a3/nv-attestation-sdk-cpp/src/nv_x509.cpp)
uses the intermediate certificate's common name. Other names need review.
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
# On this same operator machine immediately before submitting the actual order:
ORDER_EPOCH=$("$PY" -I -c 'import time; print(time.time())')
# As soon as Verda assigns the IP, while the guest may still be booting:
"$PY" -I -B verda/client.py receive "$IP" --measurement "$PIN" --expect-issuer "$ISSUER_SHA256" \
  --checker "$CHECK" --order-epoch "$ORDER_EPOCH" --wait-ready 180 \
  --nv-image "$LOCAL_VERIFIER_ID" --output "$HOME/.mindseed/cache/$RUN_ID"
"$PY" -I -B verda/evaluate.py "$HOME/.mindseed/cache/$RUN_ID" --llama-dir "$MINDSEED_LLAMA_DIR"
```

For a single-use diagnostic boot, replace `--output DIR` with
`--verify-only`. It checks the same fresh session-bound CPU and GPU
evidence and closes before the authorization message. A successful receipt
is **not** a check of subsequent fabric activation, training or delivery.
The guest exits on disconnect. Delete the VM even if verification fails.

`--wait-ready` retries transient TCP connection failures to the assigned
worker on port 8443. Each connect gets up to ten seconds, bounded by the
remaining deadline. The default is a single attempt. A TCP timeout is not a
rejected hardware report. Never restart the clock on readiness. A failed
TLS handshake, appraisal, job or download ends the attempt. The Turin
checker fetches the AMD VCEK and revocation list concurrently; both must
pass verification before the GPU evidence can authorize a job.

The v6 session runs exactly one 49,297,408-parameter model from scratch on
1B targets. Rebuild and remeasure the guest: the older paired and unfused
images cannot agree on the new attestation challenge. Before enabling
the GPUs the guest puts new sockets in a loopback-only network namespace,
including PyTorch's rendezvous server. Only the established operator connection
is used for delivery. After sealing
the result the guest removes the RAM-backed export and checks that GPU
ReadyState is off before transmitting any ciphertext.
Only a sealed model and receipt are returned, and the client checks the
recipe, parameter and target counts, length and digest before acknowledgement.
The local GGUF is plaintext in a private directory. The greedy probes
never execute generated code. Prefix hits on these 12 public examples do
not measure general reasoning or guarantee novel answers.

The five-minute target is **order to locally verified GGUF**, including
provisioning, boot, attestation, training, export, transfer and local readback.
Only an operator-supplied order timestamp produces `order_to_cache_seconds`
and `under_five_minutes`. The guest cannot supply these fields. Without a
timestamp, `connect_to_cache_seconds` is a staged result only. Local inference
and billing through terminal deletion are measured separately.

The receipt's `client_stages_seconds` splits `connect_to_cache_seconds`
into listener wait and TLS, evidence collection, verification, the wait
for the first result byte, download, and decryption through verified local
readback. Add `order_to_connect_seconds` (order to first connection attempt)
once. Don't also add `process_seconds`: it is inside the wait for the result,
which also includes GPU readiness checks, teardown and sealing.

The [public comparison](education.md#ms-50m-on-one-billion-targets)
spent 163.83 seconds in the staged fused process. That would leave
136.17 seconds for **all** other work on a 300-second clock, assuming
identical training speed. Neither that assumption nor the cold-start time
has been verified with confidential hardware. Only the live receipt counts.

On 2026-12-28 a separate FIN-03 CPU test copied 4,729 MiB of generated
data from scratch disk to RAM in 8.10 s and checked it with BusyBox SHA-256
in 3.14 s. Three 52,615,968-byte synthetic returns from that CPU to an M4 Max
took 29.63, 18.10 and 19.36 s from requesting the payload through local
readback. These were sealed bytes over one established mutual TLS connection
inside an SSH tunnel, using disposable identities. No weights, GPU, real
boot disk or hardware evidence were involved. The staged process above plus
the median return leaves about 117 s for the rest, **not** a measured cold
start. A different network path, confidential memory or slower GPU collectives
can change the budget substantially.

Preloading the inputs in the disk does not stage that disk at the provider.
[Installing a custom OS](https://docs.verda.com/confidential-computing/booting-a-custom-os/)
after ordering requires transfer and two stop/start cycles. Include all of
that time if used. For a fast cold launch, the [Verda instances API](https://api.datacrunch.io/v1/docs)
accepts a detached **OS** volume ID in the `image` field. An extra data
volume in `existing_volumes` is not bootable this way. Confirm the exact
pre-staged disk can launch in the qualified location on the requested
confidential Spot SKU. The disk ID is not evidence: still verify the live
launch against the local pin. Do not add a startup script or SSH service.

Record the terminal deletion event separately.
A [shutdown is still billable](https://docs.verda.com/instances/shutdown-and-delete/);
the operator must delete the rental and verify disk cleanup on every exit.

## Neon kernel check

On 2026-12-28 we tested two Neon implementations on one non-confidential
8 x B300 Spot node. Both matched the prior SM103 Q/K kernel bit for bit
on both outputs and four gradients for five batch/sequence pairs: (1,1),
(2,17), (7,333), (3,1024) and (16,1024). The compact version in
[`kernels/qk.cu`](../kernels/qk.cu) avoids packed loads. Its average
sampled step time was within 0.1% of the packed version.

Each trial started eight fresh processes and ran 128 synthetic updates.
We ran the rows in order and then in reverse. Process time includes startup,
correctness checks and teardown; step time is rank zero's median for
updates 9-40.

| Launcher and Q/K | Process seconds, first / reverse | Step ms, first / reverse |
| --- | ---: | ---: |
| torchrun, compact | 47.29 / 46.43 | 15.305 / 15.299 |
| direct, compact | 44.18 / 44.18 | 15.327 / 15.315 |
| direct, packed | 44.13 / 43.78 | 15.343 / 15.332 |

The direct launcher saved 2.68 seconds on average with the same compact
kernel by avoiding a ninth PyTorch import. To repeat that comparison on an
isolated node with loopback only, use the [torchrun trial](education.md#fused-qk-benchmark)
with `--fused-qk` and time this command:

```sh
time .venv/bin/python -I -B scripts/launch_8gpu.py - .local/kernels --synthetic --timings --steps 128 --fused-qk
```

These are not confidential runs. They do not measure ordering, boot,
attestation, training on the Education mix or delivery of encrypted weights.

## Diagnostic protocol

Use only locally reviewed and pinned tools in a trusted Linux installation:
[snpguest](https://github.com/virtee/snpguest) in the guest,
the locked operator verifier above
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
  original collection response against the AMD binding before extracting
  its `evidences` array for [NVIDIA's saved-file verifier](https://github.com/NVIDIA/skills/blob/main/skills/nvat-install-and-guide/references/install-and-docs.md).
  It never uses claims supplied by the worker. Require eight distinct devices with matching nonces, secure
  boot, debug disabled, validated measurements and good certificate status.
  Vendor collateral lookups require network access. Never publish reports.

```sh
# Guest, before GPU readiness. Directory must not exist.
python3 -I -B scripts/verda_evidence.py collect "$SCRATCH" \
  --challenge "$CHALLENGE" --leaf-sha256 "$GUEST_CERT_SHA256"

# Separate trusted verifier. References below must come from local policy.
python3 -I -B scripts/verda_evidence.py verify "$COPY" --checker "$CHECK" \
  --challenge "$CHALLENGE" --leaf-sha256 "$OBSERVED_CERT_SHA256" \
  --measurement "$LAUNCH_SHA384" --minimum-tcb "$MIN_TCB" --gpu-hwmodel "$GPU_HW_MODEL"
```

The diagnostic commands do not enable GPUs. No successful hardware run is
implied by the test suite, which uses simulated GPU claims. A diagnostic CLI
success is not an authorization to substitute that channel for mTLS.
