# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the pinned local token streams from an existing read-only base cache."""
import sys
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts")]
from prepare_mix import documents, tokenize

from mindseed import mix, pack


def rebuild(store, output):
    manifest = mix.load(output, mix.MS50_ROOT)
    model = pack.limited(output / "tokenizer.model", 1048576)
    if pack.digest(model) != manifest["vocab_sha256"]:
        raise ValueError("unexpected tokenizer")
    tok = spm.SentencePieceProcessor(model_proto=model)
    for name, count in mix.TARGETS.items():
        checksum = tokenize(tok, documents(store, manifest["roots"][name]),
                            output / (name + ".u16"), count, 24)
        if checksum != manifest["sha256"][name]:
            raise ValueError(f"wrong public cache for {name}")
    mix.verify(output, manifest)
    print("verified public cache:", manifest["root"])


if __name__ == "__main__":
    rebuild(Path("/opt/mindseed-bases"), ROOT / ".local/ms-50m-1b")
