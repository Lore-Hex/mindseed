#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Public Project Oak vector + historical AMD CRL. No rental, keys or live evidence.
set -eu
cd "$(dirname "$0")"
base=https://raw.githubusercontent.com/StogasAI/stogas/1ce47737cff6a527548a7601c4cab8bdb1c28630/tests/fixtures/sev-snp
cache=../../.local/turin
mkdir -p "$cache"
fetch() {
    file="$cache/${1##*/}"
    if test -f "$file"; then
        printf '%s  %s\n' "$2" "$file" | shasum -a 256 -c -
        return
    fi
    tmp=$(mktemp "$file.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    curl -q --proto '=https' --fail --silent --show-error --connect-timeout 5 \
        --max-time 20 --retry 3 --retry-max-time 45 "$base/$1" -o "$tmp"
    printf '%s  %s\n' "$2" "$tmp" | shasum -a 256 -c -
    mv "$tmp" "$file"
    trap - EXIT
}
fetch oak/turin-report.bin 3f44a09b769aae243b2c603c2a6f53d4b1cf5feb36b380ea29adcf47da847e20
fetch oak/turin-vcek.der 14889815724988d463b971dc409aa00ff1f24b7d3fa3b3c55efb3b2aa9bd6919
fetch amd-kds/turin.crl 949c93ca3adad3846ed4ab713cf418b751290dfacdfd0e8b1c2bec5d8dc7bdd7
cargo test --release --locked
