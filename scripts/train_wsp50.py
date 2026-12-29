# SPDX-License-Identifier: Apache-2.0
"""Supervised MS-50M post-training. Reads training splits only, writes a private local build."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import score_classroom
import wsp

from mindseed import local, train

TRAIN = "d48430966511f4ab2c4e110f0bba434795602372439d13e202f4b2a229480ab2"
TRACES = "c392a44db0bad1300ee6b7b0c437bdfa15605f366de79df40f98249410a6fca0"
TOKENIZER = "d9d35abcb67b846e741175959992370c06696bae9c0cd1378f8f3c8e15d81c98"
WINDOW = 1024
MASK = -100


def tokenizer(path):
    if local.file_hash(path) != TOKENIZER:
        raise ValueError("expected original MS-50M tokenizer")
    return spm.SentencePieceProcessor(model_file=str(path))


def checked_rows(path, expected):
    if local.file_hash(path) != expected:
        raise ValueError(f"wrong data revision: {path.name}")
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            yield json.loads(line)


def external(root):
    raw, worked = {}, {}
    for row in checked_rows(root / "train.jsonl", TRAIN):
        key = row["prompt"].strip()
        value = (row["task"], row["answer"])
        if raw.setdefault(key, value) != value:
            raise ValueError("conflicting answers")
    for row in checked_rows(root / "traces.jsonl", TRACES):
        msg = {m["role"]: m["content"].strip() for m in row["messages"]}
        key = msg["user"]
        if key not in raw or worked.setdefault(key, msg["assistant"]) != msg["assistant"]:
            raise ValueError("unmatched or conflicting trace")
    if (len(raw), len(worked)) != (36742, 20742):
        raise ValueError("unexpected unique training counts")
    for key, (kind, answer) in raw.items():
        explanation = worked.get(key)
        # The construct label is the requested truth table, not a weight program.
        if kind == "construct":
            if not explanation or "\\boxed{" not in explanation:
                raise ValueError("construction needs a verified weight program")
            answer = explanation.rsplit("\\boxed{", 1)[1].split("}", 1)[0]
        yield question(key), str(answer), explanation


def question(text):
    return text.strip() + "\nAnswer:"


def observation(errors):
    return "ReLU probe errors: " + " ".join(map(str, errors)) + "\nMixed coefficients and action:"


def tools():
    before, target, _ = wsp.teacher(wsp.problems()[0])
    for obs, row in zip(before.tolist(), target.tolist(), strict=True):
        u, v, op, a, b, gain = row
        call = (
            "stop"
            if op == wsp.STOP
            else f"write_relu {a - wsp.LIMIT} {b - wsp.LIMIT} {gain - wsp.LIMIT}"
        )
        yield observation(obs), f"{u - wsp.LIMIT} {v - wsp.LIMIT} {call}", None


def encode(tok, examples):
    # A short answer can be scored independently. Verify it in natural language
    # on worked examples, including the source's final boxed answer.
    prompts, answers, checks = zip(*examples, strict=True)
    lhs = tok.encode(list(prompts), add_bos=True, num_threads=4)
    rhs = tok.encode(list(answers), num_threads=4)
    work = tok.encode(["Check: " + c if c else "" for c in checks], num_threads=4)
    for prompt, answer, check in zip(lhs, rhs, work, strict=True):
        yield prompt, answer + [tok.eos_id()] + (check + [tok.eos_id()] if check else [])


def windows(rows, length=WINDOW):
    # Preserve every completion token. Long solutions continue with a short
    # masked overlap, and examples are separated by EOS/BOS in the pack.
    x, y = [], []
    for prompt, completion in rows:
        ids = prompt + completion
        labels = [MASK] * (len(prompt) - 1) + completion
        start = 0
        while start < len(labels):
            overlap = min(start, length // 8)
            end = min(len(labels), start + length - overlap)
            piece = ids[start - overlap : end]
            target = [MASK] * overlap + labels[start:end]
            if any(t != MASK for t in target):
                if len(x) + len(piece) > length:
                    yield x + [0] * (length - len(x)), y + [MASK] * (length - len(y))
                    x, y = [], []
                x.extend(piece)
                y.extend(target)
            start = end
    if x:
        yield x + [0] * (length - len(x)), y + [MASK] * (length - len(y))


def log(**fields):
    print(json.dumps(fields), flush=True)


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    cache = local.cache_dir()
    build_id = local.resolve_id(cache, args.build_id)
    path, plan = local.checked_build(cache, build_id)
    if (plan["profile"], plan["quant"], plan["recipe"]) != (
        "ms-50m",
        "Q8_0",
        "public-read400-v1:format",
    ):
        raise ValueError("expected local Format Q8")
    tok = tokenizer(args.tokenizer)
    examples = list(external(args.data)) + list(tools())
    random.Random(args.seed).shuffle(examples)
    data = torch.tensor(list(windows(encode(tok, examples))), dtype=torch.int32)
    run_info = {
        "base": build_id,
        "seed": args.seed,
        "batch": args.batch,
        "examples": len(examples),
        "windows": len(data),
        "supervised_tokens": int((data[:, 1] != MASK).sum()),
        "input_tokens": len(data) * WINDOW,
        "torch_version": str(torch.__version__),
    }
    log(**run_info)
    model = score_classroom.load_q8(path).train().to(args.device)
    train.Block.pack_projections = True
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.0002,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=args.device == "mps",
    )
    steps = math.ceil(len(data) / args.batch)
    started = time.monotonic()
    losses = []
    for i, rows in enumerate(data.split(args.batch)):
        x, y = rows.long().to(args.device).unbind(1)
        warm = min(1.0, (i + 1) / max(1, steps * 0.04))
        opt.param_groups[0]["lr"] = 0.0002 * warm * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=args.device, dtype=torch.bfloat16, enabled=args.device == "mps"
        ):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=MASK)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == steps:
            mean = torch.stack(losses).mean().item()
            if not math.isfinite(mean):
                raise ValueError("nonfinite training loss")
            log(step=i + 1, steps=steps, loss=mean, seconds=time.monotonic() - started)
            losses.clear()
    run_info["train_seconds"] = time.monotonic() - started
    run_info["parameters"] = sum(p.numel() for p in model.parameters())
    with (args.output / "model.pt").open("xb") as fp:
        torch.save(model.cpu().state_dict(), fp)
    run_info["sha256"] = local.file_hash(args.output / "model.pt")
    with (args.output / "receipt.json").open("x") as fp:
        json.dump(run_info, fp, indent=2)
    log(**run_info, total_seconds=time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("build_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=831)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("positive batch required")
    args.output.mkdir(mode=0o700)
    run(args)
