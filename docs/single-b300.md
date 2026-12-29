# One confidential B300

The [Confidential Cloud GPU guide](https://console.confidential.ai/docs/gpus)
distinguishes Spot stock from a reservation (minimum seven days). For a
one-hour cap, do not buy a reservation. The read-only check below needs a
Cloud catalog credential in the environment, not an inference token:

```sh
python3 -I -B scripts/cc_prices.py confidential --profile ms-50m --single-b300
```

The 2026-12-29 catalog offered `g1-b300.1x` and `g1m-b300.1x` at $4.30/hour
with Intel TDX and an active `confos-gpu` image in both `latam-central-1`
and `us-southwest-1`. Neither region reported available Spot capacity during
the trial. This was not a deployment. Delete the machine rather than
stopping it if the job finishes early or a check fails.

## Guest verification

Use only a dedicated, ephemeral launch public key. Disable GPU metrics.
Do not attach a model disk. Independently authenticate the ConfOS release
and verify its reference manifest digest, then supply its trusted TDX
measurements. Never take those measurements from the live guest's quote.
On a trusted Linux x86-64 client with the
[pinned verifier](https://console.confidential.ai/docs/attestation):

```sh
python3 -I -B scripts/confos_guest.py "$GUEST_IPV4" --verifier ./attestation-cli \
    --launch-key "$UNIQUE_PUBLIC_KEY" --mrtd "$MRTD" --rtmr1 "$RTMR1" --rtmr2 "$RTMR2"
```

The helper requests fresh, nonce-bound CPU and GPU evidence. It emits one
Ed25519 known-host entry only after verifying the signed claims, including
the exact launch file in RTMR3. Require success, pin only that entry and
disable agent forwarding, password login and other host-key sources. A
not-ready response is not a pass; any later attempt needs a fresh nonce.
After verifying the guest, check `CONFOS_EXPECTED_GPUS=1 general-purpose-gpu-check`
and confirm the device is a B300. The quote checks Blackwell architecture,
not an exact SKU or software subsequently copied over SSH. Shared switches
are not attested on a one-GPU VM. Only public benchmark data is eligible.
This verifier has fixture coverage, not a successful live GPU receipt.

## Time limits

Budget 450 seconds per eight-B300 order or 3,600 per single B300,
including provisioning, not just the training loop. Arm an independent
operator cleanup guard before submitting an order. Start deletion 10 seconds
early at the latest, or immediately on return, error or preemption. Verify
that compute, scratch storage and temporary keys are gone. Do not allow a
retry to reset the clock. Guest timeouts alone cannot remove a cloud VM.

The public single-device trainer accepts `--single-b300` and
`--gpu-ordered-at UNIX_SECONDS` with `--public-mix format-200`. It uses the pinned SM103
loss kernel and sums eight microbatches per update. It requires the
original order time, not the time the guest became ready. As with the
other public benchmarks, run only behind the separate verification and
cleanup gates in a network-isolated process, with swap off, using tmpfs
and an encrypted return. No private slot or attestation claim is enabled.

For the short Verda trial, require the quoted launch price with
`expected_price_per_hour` and set `spot_min_commitment=false`.
[Verda](https://api.verda.com/v1/docs) rejects `max_price_per_hour`
without a ten-minute minimum. A launch-price check is not a persistent
price cap. GPU-hours are equal at the two time limits, not necessarily
the dollar charge or number of tokens.
