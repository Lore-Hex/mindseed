# Mindseed security boundary

This is a research pilot. Use public or fictional text only. Do not submit
passwords, customer data or anything you cannot safely disclose. Do not
execute code directly from unknown removable media.

| Check | What it establishes | What it does not establish |
| --- | --- | --- |
| Trusted host: `verify --usb` with both pins | Exact source list, source hashes, manifest root and chunk integrity | Publisher identity without trusted external pins, licensing, or quality of the text |
| Hosted preview: `--dry-run --check-api` | Fresh Google evidence binds the private dispatcher's TLS certificate to an approved production TDX instance and image; the pinned connection reports the expected worker image | Attestation of a running GPU worker, a valid ticket or available GPU capacity |
| Client and worker: Google-signed evidence | Fresh binding of the recipient, worker TLS leaf and job credential digest to a pinned image and instance, with production Confidential Space, TDX and GPU claims | Independent NVIDIA verification, physical security, or proof of memory erasure |
| Encrypted return | Sealed response, checked length, ciphertext and GGUF hashes, matching recipe and acknowledgement | A durable download or a retry guarantee after disconnect |
| Local `cache verify` | Model hash and recipe ID agree with the local receipt | Authenticity against an attacker able to replace the receipt and model, or encryption at rest |

The dispatcher sees connection metadata, admission credentials, timing and byte
counts. The initial untrusted connection receives only a random challenge.
The client pins the attested certificate before sending any credential. It
then verifies a separate worker inside the tunnel before sending training data.
IAP controls network access but is not the source of either attestation.
Do not put keys in URLs, CLI arguments, Git, USB packs or bug reports. The
local model and receipt are plaintext. Protect the computer and its backups.
Treat trained models as sensitive even if you no longer keep the source text.

See [slot verification](docs/slot.md#what-the-client-verifies) for the checks.
Report concerns privately via GitHub's **Report a vulnerability** control
when available, or use [TrustedRouter support](https://trustedrouter.com/support)
with the subject "Mindseed security". Share the release, platform, affected
step and a minimal fictional example. Never include credentials or user data.
