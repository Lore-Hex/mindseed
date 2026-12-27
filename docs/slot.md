# ms-734k: one public-data training slot

The only accepted job is a fresh 734,272-parameter decoder, 160 AdamW updates,
81,920 token positions, and Q8_0 export on the tiny public signals exercise.
It memorizes sample text. It is not a general assistant or a benchmark of
`ms-124m`. The API does not accept files, prompts, code, URLs, training
options or pre-existing checkpoints.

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
3. Only on the same TLS 1.3 connection does the client POST the same binary
   body to `/v1/train` with Bearer authorization. The server admits one job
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
