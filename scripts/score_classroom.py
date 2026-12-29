# SPDX-License-Identifier: Apache-2.0
"""Score one verified MS-50M Q8 build locally. Prints metrics, not generated text."""
import argparse
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts", "verda")]
import evaluate
from prepare_classroom import ARC_SHA, held_pair

from mindseed import local, mix

ARC_TEST_SHA = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"


def arithmetic():
    rng = random.Random(730)
    for op in "+-*/":
        cases = []
        for a in range(1, 31):
            for b in range(1, 21):
                if (op in "*/" and min(a, b) < 2) or (op == "-" and b > a):
                    continue
                left = a*b if op == "/" else a
                if held_pair(left, b):
                    answer = {"+": a+b, "-": a-b, "*": a*b, "/": a}[op]
                    cases.append((op, left, b, answer))
        yield from rng.sample(cases, 25)


def correct_integer(text, target):
    return bool(re.match(rf"\s*{target}(?![\w]|[.,]\d)", text))


def arc_questions(path, *, test=False):
    import pyarrow.parquet as pq

    if local.file_hash(path) != (ARC_TEST_SHA if test else ARC_SHA):
        raise ValueError("wrong ARC file")
    rows = []
    for obj in pq.read_table(path).to_pylist():
        choices = [" ".join(s.split()) for s in obj["choices"]["text"]]
        if len(choices) == len(set(choices)) == 4:
            label = obj["choices"]["label"].index(obj["answerKey"])
            prompt = "Question: " + " ".join(obj["question"].split()) + " Answer:"
            rows.append("\n".join([prompt, str(label), *choices]))
    if len(rows) != (2365 if test else 567):
        raise ValueError("changed ARC subset")
    return rows


def arc(model, tools, path, *, test=False, metal=False, sample=False):
    questions = arc_questions(path, test=test)
    if sample:
        if not test:
            raise ValueError("the 100-item reference uses ARC-Easy test only")
        questions = random.Random(1997).sample(questions, 100)
    with tempfile.TemporaryDirectory() as temp:
        data = Path(temp) / "four-choice.txt"
        data.write_text("\n".join(questions) + "\n", encoding="utf-8")
        device = (["--device", "MTL0", "--gpu-layers", "99", "-t", "2", "-tb", "2"]
                  if metal else ["--device", "none", "--gpu-layers", "0", "-t", "4"])
        cmd = [local.runtime(tools, "llama-perplexity"), "-m", model, "--offline",
               *device, "--hellaswag",
               "--hellaswag-tasks", str(len(questions)), "-c", "4096", "-f", data]
        raw = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=900,
                                      env=local.environment())
    scores = re.findall(rb"(\d+)\t([0-9.]+)%\t\[", raw)
    if [int(i) for i, _ in scores] != list(range(1, len(questions) + 1)):
        raise ValueError("incomplete ARC results")
    # b13733 uses the same fixed task permutation for both models.
    totals = [0] + [round(int(i)*float(percent)/100) for i, percent in scores]
    outcomes = [b-a for a, b in itertools.pairwise(totals)]
    if not set(outcomes) <= {0, 1}:
        raise ValueError("invalid running accuracy")
    return outcomes


def paired(before, after):
    if not before or set(before + after) - {"0", "1"}:
        raise ValueError("expected nonempty binary outcomes")
    changes = [int(b)-int(a) for a, b in zip(before, after, strict=True)]
    wins, losses = changes.count(1), changes.count(-1)
    # Exact two-sided McNemar: under equal accuracy, each discordant pair
    # is equally likely to favor either model.
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return {"wins": wins, "losses": losses, "delta_pp": 100 * (wins-losses)/len(changes),
            "p": min(1.0, 2 * tail / (2**n))}


def load_q8(model_path, *, dims=None):
    import gguf
    import torch

    from mindseed import train

    torch.set_num_threads(3)
    model = train.Decoder(dims or local.PROFILES["ms-50m"], 8192)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for tensor in gguf.GGUFReader(str(model_path)).tensors:
            data = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
            target = params.pop(tensor.name)
            if tuple(target.shape) != data.shape:
                raise ValueError("unexpected tensor shape")
            target.copy_(torch.from_numpy(data.copy()))
        if params:
            raise ValueError("missing tensors")
    return model.eval()


def perplexity(model_path, base):
    from mindseed import train

    ref = mix.load(base, mix.MS50_ROOT)
    bank = train.evaluation_bank(base, "cpu", digest=ref["heldout_sha256"], vocab_size=8192)
    return {k: math.exp(v) for k, v in train.evaluate(load_q8(model_path), bank).items()}


def score(args):
    cache = local.cache_dir()
    build = local.checked_build(cache, local.resolve_id(cache, args.build_id))
    if not build or build[1].get("profile") != "ms-50m" or build[1].get("quant") != "Q8_0":
        raise ValueError("expected cached MS-50M Q8")
    model, plan = build
    if args.test:
        outcomes = arc(model, args.llama_dir, args.arc, test=True, metal=args.arc_metal,
                       sample=args.sample_100)
        return {"root": plan["root"], "arc": sum(outcomes), "arc_order": "".join(map(str, outcomes)),
                "arc_n": len(outcomes), "sample_seed": 1997 if args.sample_100 else None,
                "arc_device": "MTL0" if args.arc_metal else "cpu"}
    completion = local.runtime(args.llama_dir, "llama-completion")

    def greedy(prefix, count):
        cmd = [completion, "--offline", "--device", "none", "--gpu-layers", "0",
               "--no-conversation", "--no-escape", "--no-warmup", "--no-display-prompt",
               "--simple-io", "--verbosity", "1", "-t", "2", "--temp", "0",
               "-m", model, "-n", str(count), "-f", "/dev/stdin"]
        return subprocess.check_output(cmd, input=prefix.encode(), timeout=45,
                                       env=local.environment()).decode(errors="replace")

    results = arc(model, args.llama_dir, args.arc, metal=args.arc_metal)
    print("ARC-Easy:", sum(results), "/", len(results), file=sys.stderr, flush=True)
    hits = [evaluate.score(greedy(p, 24), pattern)["prefix_hit"]
            for _, p, pattern in evaluate.PROBES]
    math_hits = dict.fromkeys("+-*/", 0)
    for op, a, b, c in arithmetic():
        math_hits[op] += correct_integer(greedy(f"{a} {op} {b} =", 8), c)
    print("Prefixes:", sum(hits), "arithmetic:", math_hits, file=sys.stderr, flush=True)
    return {"root": plan["root"], "arc": sum(results), "arc_order": "".join(map(str, results)),
            "arc_device": "MTL0" if args.arc_metal else "cpu",
            "arithmetic": math_hits, "prefix": hits, "perplexity": perplexity(model, args.base)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_id")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--arc", type=Path, required=True)
    parser.add_argument("--test", action="store_true", help="only run the larger ARC-Easy test split")
    parser.add_argument("--sample-100", action="store_true",
                        help="with --test, score the fixed 100-question subset (seed 1997)")
    parser.add_argument("--arc-metal", action="store_true",
                        help="use Apple Metal for ARC only; use the same backend for every comparison")
    parser.add_argument("--llama-dir", type=Path, default=os.getenv("MINDSEED_LLAMA_DIR"))
    args = parser.parse_args()
    if args.sample_100 and not args.test:
        parser.error("--sample-100 requires --test")
    print(json.dumps(score(args), allow_nan=False))
