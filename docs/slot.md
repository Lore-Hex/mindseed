# Mindseed: one on-demand Spot H100

The pilot is for approved, non-sensitive text. A ticket permits **one** VM,
not unlimited retries. No cloud credentials on the drive. No account signup,
customer billing, public key issuance or guarantee of Spot availability.
The dispatcher is private. For online commands an authorized operator must
keep the following tunnel open in a separate terminal on the client computer.
Do not share operator credentials. An offline preview needs no tunnel.

```sh
gcloud compute start-iap-tunnel mindseed-dispatch-01 8443 \
  --local-host-port=127.0.0.1:18443 --zone=us-east5-b --project=mindseed-cc-20261227
```

## From a verified USB bundle

Use a trusted Python environment on the computer. Verify the bundle as in the
README. Do not put the ticket, dependencies, training results or private
material on the distribution drive. The remote client does not need Torch.

```sh
export UV_PROJECT_ENVIRONMENT="$HOME/.mindseed/hosted-tools"
uv sync --locked --python 3.12 --extra slot --no-install-project --no-dev
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
```

## Preview before training

```sh
"$PY" -I -B mindseed.py hosted --education --dry-run
"$PY" -I -B mindseed.py hosted --education --dry-run --check-api
```

The first command works offline. The second attests the CPU dispatcher,
then checks its advertised worker image over pinned TLS with `GET /v1/info`.
Neither can redeem a ticket or launch a GPU.
Add `--key-file` to a preview to check local permissions, key format and
cache status. This does not check server entitlement or Spot capacity.
The selection hash in a preview may identify the input; do not publish it
for private files.

## Train once

```sh
KEY="$HOME/.mindseed/spot.key"  # issued separately, owner-only
"$PY" -I -B mindseed.py hosted --key-file "$KEY" --education
```

This sends a 32-byte selection **inside** the attested connection. It selects
ms-24m (23,822,880 parameters), with up to 33,554,432 distinct target positions
drawn from FineWeb-Edu-Dedup, Cosmopedia v2 and Python-Edu. The 25,600-piece
vocabulary is fitted on the public mix. No model weights are reused.
The trainer checks the window and vocabulary digests, loads token IDs onto
the GPU once, and stops after 2,048 updates or at the first step boundary
after 90 training seconds. Use `metrics.trained_tokens`, not the maximum,
for completed work. This is not a full epoch over the 1B parent corpus.

### 124M education pilot

Use a dedicated 124M ticket, **not** a standard six-minute ticket. The
first command below checks the live configuration without spending anything.
The second redeems one ticket. Neither accepts files or pieces with this preset.

```sh
"$PY" -I -B mindseed.py hosted --education --profile ms-124m --dry-run --check-api
"$PY" -I -B mindseed.py hosted --education --profile ms-124m --key-file "$KEY_124"
```

This profile starts from random weights with 124,276,992 parameters. It has
8,192 batches (134,217,728 available targets) and stops after 120 seconds
of updates at a batch boundary, or when the windows run out. The 600-second
VM budget includes startup, validation, export and download. Leave room for
at least 133 MB of local storage. A ten-minute ticket does not reserve capacity.

`metrics.heldout` reports next-token loss (nats; lower is better) before and
after training, before Q8 quantization. Each source contributes the first
1,024 targets from eight distinct documents excluded by the importer's
document hash split. This small check detects learning on unseen documents;
it does not rule out near-duplicates or test factual accuracy or instruction
following. `metrics.trained_tokens` is the actual count. The max is a ceiling,
not a promise. `admission_and_allocation_seconds` ends at the broker's
RUNNING response; `boot_to_worker_seconds` ends at tunnel readiness.

### Mixed inputs

**Alternative, not a second command on the same key**:

```sh
"$PY" -I -B mindseed.py hosted ./sample.txt --key-file "$KEY" \
  --piece fineweb-edu-dedup:0:4096 --piece cosmopedia-v2:1:4096 --piece python-edu:2:4096
```

This trains ms-734k on the supplied text plus those pieces. Give individual
UTF-8 files, a verified text pack, or a dedicated folder of .txt, .md, .json,
.jsonl and .py files. Text and code are never executed. Only select files you
are entitled to use. Local filenames are not sent. Do not select your home
directory. A piece is `name:zero-based-part-index:UTF-8-byte-limit`. The
worker validates the selected Merkle manifest and entire chunk, extracts
the text fields in order, and truncates the selected prefix at a character
boundary. Up to 16 selections, **4 MiB combined** including local bytes
and separators. No implicit sampling of oversized local datasets. The text
pilot uses a fixed public vocabulary with byte fallback. It is intended to
test the pipeline, not produce a capable assistant. Do not combine these
inputs with `--education`.

Run either result locally from its printed build ID, with a separately
installed llama.cpp, without a network connection:

```sh
"$PY" -I -B mindseed.py run BUILD_ID --llama-dir /absolute/path/to/llama.cpp/tools \
  --tokens 32 --prompt "The reason is"
```

The encrypted response is decrypted on the computer. The cached GGUF and
receipt are **plaintext**, under the user's private `~/.mindseed/cache`.
Enable disk encryption. Repeating the same command with the same inputs and
ticket checks the local receipt and file hash before making any network call.

## Measured run

One cold start on 2026-12-27, us-east5-a, single Spot H100 80 GB, Intel TDX,
production Google Confidential Space. This is an observation, not an SLA.
The API admission and VM startup took 206.466 seconds. The remaining 114.744
seconds included the hardware and image check (9.074 s), request through
download (105.226 s), local decryption and save (0.352 s), and acknowledgement.
End to end: **321.211 seconds**, 21 seconds over the five-minute target.

| Within the training request | Observed |
| --- | ---: |
| Parameters | 23,822,880 |
| 2,048 updates x 16 contexts x 1,024 targets | 33,554,432 targets |
| Decoded target text, excluding initial context tokens | 146,902,034 UTF-8 bytes |
| Training loop | 49.369 s, 679,668 targets/s |
| Training and export including the loop | 54.639 s |
| First / last training batch loss | 10.308 / 4.988 |
| Encrypted body | 25,935,738 bytes in 7.588 s |
| Saved Q8_0 GGUF | 25,934,880 bytes |

The client verified the hash, received a delivery acknowledgement, loaded
the model with CPU-only llama.cpp on an M4 Max and reopened it from cache.
A geography completion was wrong and repetitive. Training loss is **not**
a held-out evaluation. No output weights, private key or cloud ticket are
included. The previous transfer stopped early: the WebSocket receiver's
64 KiB limit was exclusive. The fixed relay uses 32 KiB frames in both
directions. No claim is made about multi-GPU training or a full 1B run.

## 124M benchmark

One cold Spot H100 in us-east5-a on 2026-12-27, using Confidential Space
and a fresh ms-124m model. The client checked signed hardware and image
evidence, decrypted the result, verified its hash and acknowledged delivery.
**369.09 seconds end to end** exceeded the five-minute goal by 69 seconds.

| Client timing | Seconds |
| --- | ---: |
| Preflight, ticket admission and VM allocation | 24.18 |
| RUNNING response to worker readiness | 166.54 |
| TLS and evidence verification | 9.21 |
| Training request through download | 167.14 |
| Local decrypt, save and acknowledgement | 2.02 |

The request included 128.11 s of trainer work (120.05 s in the update
loop) and 7.47 s to receive 132,719,766 encrypted bytes. The final Q8_0
GGUF was 132,718,528 bytes. GGUF inspection counted 124,276,992 parameters.
1,781 updates x 16 contexts x 1,024 targets = **29,179,904 targets**,
243,066 per second. Decoding the target positions in each context separately
gave 127,757,326 UTF-8 bytes; this is not the compressed cache size.

| Held-out source | Initial loss | Final loss |
| --- | ---: | ---: |
| FineWeb-Edu-Dedup | 10.328 | 4.973 |
| Cosmopedia v2 | 10.304 | 4.470 |
| Python-Edu | 10.265 | 2.816 |

Local CPU inference on an M4 Max worked, but both "The capital of France is"
and "def add(a, b):" produced repetitive, incorrect continuations. This is
a pipeline benchmark, not a demonstration of a usable assistant.

The dedicated pretokenized image is 3.45 GB compressed vs 5.22 GB for the
mixed-input image. Allocation to tunnel readiness including preflight took
190.72 s vs 206.47 s in the 24M pilot. These are two observations, not
a controlled comparison. VM start to delete request was about 347 seconds.
The VM and its disk were removed; no GPU was kept warm.

## API contract

- Send only a fresh 32-byte hex-encoded challenge to
  `POST /v1/dispatcher-evidence`. Verify the Google-signed dispatcher audience,
  challenge and certificate binding, production TDX policy, project, image
  digest and numeric instance ID. Pin that leaf on all subsequent calls.
  Never take expected identities from the peer or fall back to an old endpoint.
- Derive separate lowercase SHA-256 hex values from the issuance seed:
  `admission:<seed>` and `training:<seed>:<sha256(dataset body)>`. Only the
  admission value goes to the dispatcher as a Bearer token. Do not put it in a URL.
- Compare the API image to the launcher's independent pin. POST the 64 ASCII
  bytes of the SHA-256 hex digest of the training value to `/v1/slots`.
  The same grant can locate its own booted worker before training. No other
  user's VM is reused. A durable create-only redemption marker is committed
  **before** creation. No VM name, address or machine type is client-selected.
  The response identifies the worker by numeric instance ID.
- Connect to `/v1/slots/stream` with the same Bearer token via WSS. The
  first message confirms the instance ID; subsequent binary frames carry
  TLS records. The client checks fresh signed evidence **inside** this tunnel
  before sending the training value and data. The dispatcher does not terminate
  the inner TLS session. See `hosted.py`, `slot.py` and `attest.py`.
- Local text mode appends canonical JSON piece triples, newline and UTF-8 to
  the 32-byte recipient key in the training POST. Education mode appends the
  pinned 32-byte window digest instead. Only use an agreed recipe. The
  encrypted receipt binds the selection, actual updates and GGUF digest.
- For ms-124m only, set `X-Mindseed-Profile: ms-124m` on both the claim
  and the WebSocket connection. Use the separately pinned image and
  `education_124.windows_sha256`. A wrong ticket type is rejected before
  redemption. Never use the server's own digest as your trust anchor.
- An invalid credential returns 401. A different active job returns 409.
  A redeemed ticket without a VM cannot create another. An uncertain
  allocation, loss of connection, preemption or capacity error needs operator
  review, not an automatic retry. The six-minute (124M: ten-minute) limit includes
  startup, training, export and transfer. Interrupted weights are not stored.

## Direct operator test

The original direct command below still runs the fixed public signals
exercise (734,272 parameters, 160 updates, 81,920 positions). It is separate
from ticket redemption and not required for a USB user.

## Reproducing the hosted setup

1. In an isolated project, prepare the three pinned public stores as in
   [Education 1B](education.md). Review usage rights before staging any
   corpus. Keep this image private. Do not push these layers to GitHub.
2. From a trusted checkout installed with the training dependencies, run
   `python -I scripts/slot_corpus.py STORE bases.tar` and
   `python -I scripts/slot_mix.py MIX slot-mix`. The first layer contains
   only the three verified manifests and their zstd chunks under
   `/opt/mindseed-bases`. Place the latter two files at
   `/opt/mindseed-mix/{windows.u16,tokenizer.model}`. Construct the
   private worker using the trainer Dockerfile and those extra layers.
   For the separate 124M worker, use
   `python -I scripts/slot_mix.py MIX slot-xl --shards LOCAL_PARQUET_DIR`.
   It checks the pinned source shards offline. Layer only
   `windows.u16`, `tokenizer.model` and `heldout.u16` at `/opt/mindseed-mix`
   on the trainer base. Omit the mixed-input store and 24M windows.
   Independently verify the manifest digest; update the launcher pins in
   `hosted.py` and rebuild the USB source checksums for each release.
3. Deploy `Dockerfile.api` by digest in a separate production TDX Confidential
   Space VM with Secure Boot, no public IP, IAP-only ingress on TCP 8443 and
   private VPC access to worker TCP 8443. Use a dedicated keyless identity
   with workload attestation and private image read access plus only the
   ticket-scoped provisioning permissions below. Change the deployment
   constants in a fork to match your own service and subnet. The service
   uses `PROJECT`, `WORKER_IMAGE` (hex digest) and `GRANTS` (colon-delimited
   admission hashes). The optional `EDUCATION_IMAGE` is the 124M digest;
   `EDUCATION_GRANTS` is a separate space-delimited list of 124M hashes.
   Empty means no 124M admissions. Never reuse a grant across profiles.
   Pin the reviewed dispatcher digest and instance ID in `hosted.py` after
   provisioning. Reissue client checksums on replacement. Check both profiles
   using the dry runs above. Do not give USB users cloud permissions or the
   dispatcher access to the owner's files.
4. Issue offline using `python -I scripts/issue_slot.py /private/path/to/key`.
   This refuses existing files and prints **only** the admission hash.
   Add that hash to the allowlist. For each grant, limit VM and disk creation
   to the two exact resource names in `us-east5-a`, each named
   `mindseed-api-` plus the first 24 hex characters of the hash. Restrict
   instance get, delete, setMetadata and setServiceAccount to the same
   worker. Only allow actAs for the slot service account, use of the private
   worker subnet, and object creation in the private `PROJECT-redeemed`
   bucket. No object overwrites, deletions or lifecycle expiry for these
   redemption records. Remove spent grants from IAM and the API when
   rotating. Do not substitute project-wide compute administration.

The public source archive is not a pre-authorized compute allocation. Never
include tickets, cloud credentials, datasets licensed separately or generated
weights. Both Spot capacity and the single active API instance can be busy.

## Spot billing

Google [quotes hourly but meters compute in seconds](https://cloud.google.com/compute/vm-instance-pricing)
after a one-minute minimum. For a normal uninterrupted run, estimate
`hourly_rate * max(60, running_seconds) / 3600`. Include guest boot, image
pull, evaluation and delivery while the VM is running. Do not use only
`train_loop_seconds` or count the entire client request as GPU time.
Use the VM lifecycle to estimate uptime and the billing export for actual
charges. The VM duration is a deletion backstop, not a prepaid block.
Confidential computing, disk, network and relay costs are separate.

## No-cost rehearsal

In the trusted source checkout, install the optional dependencies and run:

```sh
uv sync --locked --extra train --extra slot
.venv/bin/mindseed-slot rehearse
.venv/bin/mindseed run BUILD_ID --llama-dir /absolute/path/to/llama.cpp/tools \
    --tokens 8 --prompt "The signal word at Copper Cove is"
```

Use the returned build ID. Expect "lantern" on this memorization exercise.
The local-only worker binds to a random loopback port and uses an in-process
certificate pin. It runs a real CPU training job and the same encryption and
download protocol, **not** a simulated hardware attestation. It never contacts
a cloud service. Results live in the owner's private ~/.mindseed/cache.

## Operator setup

Use a separate GCP project. The [Google deployment guide](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/deploy-workloads)
requires one Spot or Flex-start H100. This experiment chooses **Spot only**.
Google lists [a3-highgpu-1g](https://docs.cloud.google.com/confidential-computing/confidential-vm/docs/supported-configurations)
for TDX with an H100. It does not attest an eight-H100 training node.

- Enable Compute Engine, IAP, Artifact Registry and Confidential Computing.
  Check global GPU and regional preemptible H100 quotas and current prices.
- In us-east5 create an isolated VPC, private subnet `mindseed-slot` with
  Private Google Access, and no public IP or NAT. Permit TCP 8443 only from
  [IAP](https://docs.cloud.google.com/iap/docs/using-tcp-forwarding) to the
  runtime identity. The operator needs IAP tunnel access and authorization to
  create and delete the instance and attach its identity.
- Use a dedicated, keyless `mindseed-slot` account with
  `roles/confidentialcomputing.workloadUser` and repository-level
  `roles/artifactregistry.reader` on the private `mindseed` repository.
  Never give the worker image-publish, infrastructure or customer-data access.
- Build the Linux amd64 Dockerfile from reviewed code. The optional
  cloudbuild.yaml uses a separate builder, targets us-east5, and checks the
  CUDA build and public root without networking. Stage only Dockerfile,
  .dockerignore, LICENSE, NOTICE, pyproject.toml, uv.lock, src/mindseed/*.py
  and examples/base/signals.{py,txt}. Do not upload the checkout, caches or
  credentials. Verify the resulting **manifest** digest independently.
  Use 64 lowercase hex digits for DIGEST, without the sha256: prefix.

## One request

```sh
.venv/bin/python -I -m mindseed.gcp --project "$PROJECT" --image-sha256 "$DIGEST"
```

This is a dry run. The zero hash is a placeholder. Only after approving cost,
set a one-use API key privately (never put it in shell history or a URL):

```sh
(
  set +x
  export MINDSEED_API_KEY="$(openssl rand -hex 32)"
  .venv/bin/python -I -m mindseed.gcp --project "$PROJECT" --image-sha256 "$DIGEST" \
      --launch-one-spot
)
```

This provisions **one billable Spot VM**, waits for the private TLS listener
through IAP, submits exactly one authenticated request and attempts deletion
on exit. The maximum VM runtime is 10 minutes, with DELETE and boot-disk
auto-deletion. Use `--minutes 6` to shorten that for a smoke test. That is a
runtime limit, not a dollar cap. Cold boot, image
pulls, storage and networking can cost extra. There is no automatic retry of
the training POST, another zone or on-demand fallback. For a creation timeout
or deletion error inspect the printed instance name and any disks before retrying.

For an already running, unused worker with a loopback tunnel and matching key:

```sh
.venv/bin/mindseed-slot train --port 18443 --project "$PROJECT" \
    --instance-id "$NUMERIC_INSTANCE_ID" --image-sha256 "$DIGEST"
```

## What the client verifies

1. The client generates a new recipient key and POSTs the 32-byte public key to
   `/v1/attest` without credentials. The SHA-256 nonce binds this key, the
   worker's ephemeral TLS certificate, the API key digest and the protocol.
2. Both ends verify the Google signature. The client pins the issuer, key
   source, audience, freshness, nonce, project, instance and image. If Google's
   token is not yet valid, wait up to 20 seconds and reverify the same token.
   Do not relax the time checks or repeat a training request.
   [Required claims](https://docs.cloud.google.com/confidential-computing/confidential-space/docs/reference/token-claims)
   include production Confidential Space, STABLE support, secure boot, TDX,
   debug disabled, SPT, ON and exactly one GCP_NVIDIA_H100. The only API key
   value configured on the VM is its SHA-256 digest.
3. Only on the same TLS 1.3 connection does the client POST the recipient key
   and optional dataset body to `/v1/train` with Bearer authorization. The server admits one job
   and checks the pinned dataset and visible GPU. An isolated child has 180
   seconds to train from scratch and write the GGUF into memory-backed scratch.
4. The response is a libsodium sealed box to the client's public key containing
   a JSON receipt, newline, and the GGUF. Only the client retains the decryption
   key. It checks the ciphertext length and SHA-256, then decrypts and checks
   the recipe, loss improvement, byte count and model hash before installation.
   It POSTs the 32-byte ciphertext hash to `/v1/received` on the same TLS session
   after saving. The worker waits up to 45 seconds for this acknowledgement.
   A disconnected request cannot retrieve the result later. Never retry the job
   just because the acknowledgement was lost.

Google's GPU driver-mode claim is not independent NVIDIA device verification.
There is no claim of independently verified RAM/HBM erasure, private-delta
protection, multi-user service, paid API metering or sub-five-minute cold start.
Do not send personal data. Model files and credentials never belong in Git.
