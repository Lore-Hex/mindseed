# One-hour confidential capacity broker

The optional operator service speaks to [VoltageGPU's Volt API](https://docs.voltagegpu.com/api-reference).
It runs on a private Unix socket on macOS or Linux, not an Internet-facing port.
It can request and release one **confidential** `h100-xlarge` VM for an hour.
This is only the capacity layer. It does not deploy code, handle payments, admit
private data, verify a running VM, train across GPUs or send weights to anyone.
The trainer in this repository is single-device. No paid launch was tested.

## Quote without renting

Install the project in a trusted checkout with `uv sync --locked`. In one
terminal, start an unarmed broker. In a second terminal use the same state path
to read the price. Stop with Ctrl-C. Use a short path for the local socket.

```sh
.venv/bin/mindseed-leases serve --state "$HOME/.mindseed/quotes"
.venv/bin/mindseed-leases quote --state "$HOME/.mindseed/quotes"
```

Only the public [price and stock feed](https://voltagegpu.com/api/pricing/snapshot)
is used by a quote. It must show eight H100s, Intel TDX and GPU attestation
availability. At the 2026-12-27 check it showed one at $63/hour, or $3.15 for
three minutes of exclusive compute. Stock and price can change. At that rate,
a $0.50 slot has 28.6 seconds before overhead. A full prepaid hour would require
126 successful $0.50 jobs to recover compute alone.

## Operator contract

Live mode requires explicit approval of spend outside the service. Use a dedicated
low-privilege service user and a provider-side budget-limited key with read, rent
and manage scopes and own-machine visibility. No billing scope. Keep the key in
the operator secret store, never the repository or the drive. Register one
operator-controlled SSH key first. The host must have the key in `VOLT_API_KEY`.
An inference API key from a different service cannot authorize this operation.

- Start `serve` in a new owner-only directory with `--live`, a unique canonical
  UUID via `--id`, a preapproved whole-VM ceiling via `--max-cents` and an exact
  `--ssh-key-id`. The Unix socket grants authority to the local operator.
  Do not expose it to customers or other local processes.
- The operator sends `rent`, `status` or `release` with the identical `--state`
  and `--id`. Only `rent` can create a charge. No other tier is substituted.
  The provider charges an hour up front. The ceiling is checked against a quote,
  **not an atomic price lock**. If the charged rate exceeds it the broker attempts
  immediate release. Set a real provider budget before arming the broker.
- The provider request includes a one-hour hard stop and an idempotency key.
  A missing or excessive stop time, wrong SKU or changed rate triggers release.
  A restart with the same state directory preserves the local lease record.
  Do not delete state, use another ID, or retry with a new key after a timeout.
  If the result is unknown, inspect the provider console before proceeding.
  On release failure or an uncertain launch, manually verify removal and billing.
- Issue `release` as soon as possible. Halting the guest or stopping the broker
  does not release the rental. The hard stop is a provider backstop. Keep the
  state directory for audit. The broker never returns SSH commands or secrets.

## Attestation boundary

The broker deliberately returns `private_data_allowed=false` even when a vendor
response says verified. Before any private upload, independently bind a fresh
nonce, the client session key and exact workload measurement to a trusted CPU
quote and all eight GPU identities. Verify the GPU topology, switches and data
path too: [NVIDIA's PPCIe documentation](https://docs.nvidia.com/attestation/attestation-client-tools-ppcie-sdk-cpp/latest/ppcie_introduction.html)
distinguishes trusting plaintext NVLink from encrypting traffic across it.
Reject missing evidence or a platform outside policy. Verify public roots inside
the guest. Require a separately reviewed encrypted return and teardown path.
Never reuse a shared private checkpoint or publish any generated model.
