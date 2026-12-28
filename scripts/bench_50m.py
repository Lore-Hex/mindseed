# SPDX-License-Identifier: Apache-2.0
"""Portable, fixed public mini-run. No model or cloud credential travels with it."""
import argparse
import json
import sys
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseed import dataset, local, mix, pack, train

BATCH, STEPS = 8, 16
PINS = {
    "ms-50m": (mix.MS50_ROOT, "d9d35abcb67b846e741175959992370c06696bae9c0cd1378f8f3c8e15d81c98",
               "53aa347f1656ad059abe0571ed7b297e03ab7b2c747ea6d8a423194a82852dd2"),
    "ms-500m": ("774c803a8379a2866d413b7ea4675b51b15d71cf83608bd18e79ad46b4369512",
                dataset.VOCAB, dataset.HELDOUT),
}
PINS["ms-100m"] = PINS["ms-50m"]


def prepare(source, dest, profile, bank):
    root, _, eval_hash = PINS[profile]
    m = mix.load(source, root)
    tok = mix.verify(source, m)
    heldout = pack.limited((bank or source) / "heldout.u16", 65536)
    if pack.digest(heldout) != eval_hash:
        raise ValueError("wrong evaluation bank")
    dest.mkdir(mode=0o700, exist_ok=False)
    pack.atomic(dest / "tokenizer.model", tok)
    pack.atomic(dest / "heldout.u16", heldout)
    streams = {n: np.memmap(source / (n + ".u16"), dtype="<u2", mode="r") for n in mix.TARGETS}
    feed = mix.batches(streams, mix.TARGETS, BATCH, 1024, 42)
    rows = b"".join(x.astype("<u2").tobytes() for x, _ in islice(feed, STEPS))
    pack.atomic(dest / "sample.u16", rows)
    print(pack.digest(rows))


def run(folder, pin, profile, llama_dir=None, *, fused_adamw=False):
    _, tokenizer_hash, eval_hash = PINS[profile]
    raw = pack.limited(folder / "sample.u16", STEPS * BATCH * 1025 * 2)
    vocab = pack.limited(folder / "tokenizer.model", 1024**2)
    if pack.digest(raw) != pin or pack.digest(vocab) != tokenizer_hash:
        raise ValueError("wrong benchmark input")
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    data = torch.from_numpy(np.frombuffer(raw, "<u2").astype(np.int64)).view(STEPS, BATCH, 1025)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    bank = train.evaluation_bank(folder, "mps", vocab_size=len(tok), digest=eval_hash)
    plan = local.plan({"root": pin}, None, profile=profile, device="mps", batch=BATCH,
                      steps=STEPS, accum=1, every=4, quant="Q8_0", seed=42)
    if fused_adamw:
        plan["fused_adamw"] = True
    with tempfile.TemporaryDirectory() as scratch:
        feed = ((x[:, :-1], x[:, 1:]) for x in data)
        model = Path(scratch) / "model.gguf"
        stats = train.fit(plan, model, True, time.monotonic(), tok, bank, feed)
        if llama_dir:
            for prefix in ("The capital of France is", "def add(a, b):\n    return"):
                print(f"Offline completion for {prefix!r}:", flush=True)
                local.run(model, llama_dir, prefix, 24)
    print(json.dumps({"torch": torch.__version__, "profile": profile, "sample": pin,
                      "fused_adamw": fused_adamw, **stats}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--profile", choices=PINS, default="ms-50m")
    parser.add_argument("--fused-adamw", action="store_true", help="MS-50M Metal trial only")
    parser.add_argument("--probe-llama-dir", type=Path,
                        help="After timing, run two public prompts via a trusted local llama.cpp")
    parser.add_argument("--bank", type=Path, help="Pinned 25.6K evaluation folder for 500M staging")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-from", type=Path)
    mode.add_argument("--expect-sample")
    args = parser.parse_args()
    if args.fused_adamw and (args.prepare_from or args.profile != "ms-50m"):
        parser.error("fused AdamW needs an MS-50M sample run")
    if args.prepare_from:
        prepare(args.prepare_from, args.folder, args.profile, args.bank)
    else:
        run(args.folder, args.expect_sample, args.profile, args.probe_llama_dir,
            fused_adamw=args.fused_adamw)
