# SPDX-License-Identifier: Apache-2.0
"""Exact greedy answer continuations on fresh worlds, with no answer choices."""

import argparse
import json
from collections import Counter
from pathlib import Path

from score_unseen import local, pack, s


def examples():
    import assemble_hinge as h
    import hinge_causes
    import hinge_numbers

    for j, module in enumerate((hinge_numbers, hinge_causes)):
        for family, text, a, b in h.probes(module, h.SEED + 10 * j):
            first, rest, _ = text.split("?")
            second = first + "?" + rest + "?"
            if not text.startswith(first + "? " + a + ".") or not text.startswith(
                second + " " + b + "."
            ):
                raise ValueError("unexpected direct answer boundary")
            yield family, family in h.HELD_OUT, a != b, first + "?", a + ".", second, b + "."


def encode(tok, rows):
    items = []
    for row in rows:
        for prompt, answer in (row[3:5], row[5:7]):
            prefix = tok.encode(prompt, add_bos=True)
            ids = tok.encode(prompt + " " + answer, add_bos=True)
            n = len(prefix)
            if ids[:n] != prefix or tok.unk_id() in ids or not n < len(ids) <= s.gpu.LENGTH + 1:
                raise ValueError("unscorable continuation")
            items.append((ids, n))
    return items


def summarize(rows, digits):
    scores = {}
    if len(digits) != 2 * len(rows) or set(digits) - set("01"):
        raise ValueError("invalid greedy result")
    for i, (family, held, changed, *_) in enumerate(rows):
        for k in (family, "unseen" if held else "seen", "changed" if changed else "stable"):
            part = scores.setdefault(k, Counter())
            a, b = digits[2 * i : 2 * i + 2]
            part.update(n=1, first=int(a), second=int(b), both=int(a == b == "1"))
    return scores


def run(cache, name, device):
    import score_reading_billion as reader
    import torch

    torch.set_num_threads(1)
    source = cache / name.removeprefix("format-") / (name + "-blocks") / (name + ".json")
    receipt = json.loads(source.read_bytes())
    store = local.cache_dir()
    path, plan = local.checked_build(store, local.resolve_id(store, receipt["build_id"]))
    if (
        receipt["recipe"] != name
        or plan["root"] != s.gpu.public_root(name)
        or plan["quant"] != "Q8_0"
        or plan["profile"] != "ms-100m"
        or plan["tokens"] != 10**9
        or local.file_hash(path) != receipt["sha256"]
    ):
        raise ValueError("wrong model")
    rows = list(examples())
    encoded = encode(reader.tokenizer(cache / "ms-50m-1b/tokenizer.model"), rows)
    model = reader.sc.load_q8(path, dims=s.gpu.trial_shape(name)).to(device).eval()
    hits = s.score_continuations(model, encoded, device, greedy=True)
    digits = "".join(str(int(v)) for v in hits)
    return {
        "recipe": name,
        "sha256": receipt["sha256"],
        "exam": pack.digest(pack.canonical(rows)),
        "scores": summarize(rows, digits),
        "order": digits,
        "device": device,
        "torch": str(torch.__version__),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("name", choices=(s.gpu.BOUNDARY, s.gpu.HINGE))
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    report = run(args.cache, args.name, args.device)
    with args.output.open("xb") as out:
        out.write(pack.canonical(report))
    print(args.name, report["exam"], flush=True)
