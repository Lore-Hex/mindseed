# SPDX-License-Identifier: Apache-2.0
"""Check exact in-window test-question overlap, not paraphrases or sources."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from score_science import SPLITS, gpu, pack, read_split


def matches(folder, ranks, recipe):
    import ahocorasick
    import sentencepiece as sp
    from train_wsp50 import TOKENIZER

    vocab = pack.limited(ranks / "tokenizer.model", 2**20)
    if pack.digest(vocab) != TOKENIZER:
        raise ValueError("unexpected tokenizer")
    tok = sp.SentencePieceProcessor(model_proto=vocab)
    probes = defaultdict(list)
    for name in SPLITS:
        for i, row in enumerate(read_split(folder, name)):
            ids = tok.encode(row["question"] if name == "sciq" else row["question_stem"])
            if not ids or max(ids) >= gpu.VOCAB:
                raise ValueError("invalid query")
            probes["".join(map(chr, ids))].append((name, i))
    trie = ahocorasick.Automaton()
    for key, refs in probes.items():
        trie.add_word(key, refs)
    trie.make_automaton()
    hits = {name: set() for name in SPLITS}
    total = 0
    for i in range(gpu.GPUS):
        batch, valid = gpu.stage_cached(ranks, {"root": gpu.public_root(recipe)}, i, gpu.STEPS)
        total += int(valid.sum())
        # Map each target ID to one code point; use an impossible ID at
        # the start of each row to avoid cross-window or padding matches.
        for j in range(0, gpu.STEPS, 128):
            data = batch[j : j + 128] % gpu.VOCAB
            data[:, :, 0] = gpu.VOCAB
            if np.min(valid[j : j + 128]) < gpu.LENGTH:
                data[:, :, 1:][np.arange(gpu.LENGTH) >= valid[j : j + 128, :, None]] = gpu.VOCAB
            for _, refs in trie.iter(data.astype("<u2", copy=False).tobytes().decode("utf-16-le")):
                for name, index in refs:
                    hits[name].add(index)
        del batch
        print(recipe, i, {k: len(v) for k, v in hits.items()}, flush=True)
    if total != gpu.BUDGET:
        raise ValueError("wrong token count")
    return {k: sorted(v) for k, v in hits.items()}


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("ranks", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = matches(args.folder, args.ranks, args.ranks.name)
    with args.output.open("xb") as f:
        f.write(pack.canonical(report))
