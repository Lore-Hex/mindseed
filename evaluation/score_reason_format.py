# SPDX-License-Identifier: Apache-2.0
"""Same-generator diagnostic, not independent transfer. Two questions, no preceding answers."""

import argparse
import json
from collections import Counter
from pathlib import Path

from score_unseen import local, pack, s


def items():
    import reason_lessons

    counts = Counter()
    # The candidate pool cannot use seeds >= 1,100,000.
    for seed in range(2_000_000, 2_100_000):
        family, text = reason_lessons.lesson(seed)
        if counts[family] >= 100 or "sign for loading" in text:
            continue
        doc, first, second, _, _ = text.split("\n\n")
        versions = []
        for qa in (first, second):
            question, response = qa.split("\n")
            label, answer = response.split(": ", 1)
            if label not in {"Answer", "A", "Reply"} or ". " not in answer:
                raise ValueError("unexpected answer format")
            answer = answer.partition(". ")[0]
            versions.append((doc + "\n\n" + question + "\n" + label + ":", answer + "."))
        if versions[0][1] == versions[1][1]:
            continue
        counts[family] += 1
        yield family, versions
        if sum(counts.values()) == 800:
            return
    raise ValueError("not enough distinct answers")


def main(args):
    import score_reading_billion as b
    import torch

    torch.set_num_threads(1)
    tok = b.tokenizer(args.cache / "ms-50m-1b/tokenizer.model")
    rows = list(items())
    encoded = []
    for _, versions in rows:
        for question, answer in versions:
            if args.content_only:
                answer = answer.removesuffix(".")
            prefix = tok.encode(question, add_bos=True)
            ids = tok.encode(question + " " + answer, add_bos=True)
            if ids[: len(prefix)] != prefix or tok.unk_id() in ids or len(ids) > s.gpu.LENGTH:
                raise ValueError("invalid question boundary")
            encoded.append((ids, len(prefix)))
    report = {
        "exam": pack.digest(pack.canonical(rows)),
        "models": {},
        "content_only": args.content_only,
    }
    cache = local.cache_dir()
    for receipt in args.receipts:
        info = json.loads(receipt.read_bytes())
        name = info["recipe"]
        path, plan = local.checked_build(cache, local.resolve_id(cache, info["build_id"]))
        if (
            name not in (s.gpu.FOCUS, s.gpu.REASON)
            or plan["root"] != s.gpu.public_root(name)
            or plan["recipe"] != "public-ablation-v1:" + name
            or plan["tokens"] != 10**9
            or plan["profile"] != "ms-100m"
            or plan["quant"] != "Q8_0"
            or info["sha256"] != local.file_hash(path)
        ):
            raise ValueError("wrong model")
        model = b.sc.load_q8(path, dims=s.gpu.trial_shape(name)).to(args.device).eval()
        ok = s.score_continuations(model, encoded, args.device, greedy=True, batch=24)
        correct = Counter()
        both = Counter()
        for (family, _), (a, b_) in zip(rows, ok.reshape(-1, 2), strict=True):
            correct[family] += int(a + b_)
            both[family] += int(a and b_)
        report["models"][name] = {
            "sha256": info["sha256"],
            "correct": dict(correct),
            "both": dict(both),
            "order": "".join(str(int(bit)) for bit in ok),
        }
        print(name, int(ok.sum()), sum(both.values()), dict(correct), flush=True)
        del model
    with args.output.open("xb") as fp:
        fp.write(pack.canonical(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("receipts", nargs="+", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    p.add_argument("--content-only", action="store_true")
    main(p.parse_args())
