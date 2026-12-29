# SPDX-License-Identifier: Apache-2.0
"""Offline induction diagnostic. The scratch circuit is NOT a language model or a new recipe."""

import argparse
import itertools
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "scripts")]
import reader_exam
import score_classroom

from mindseed import local, mix, pack, train

DIMS = local.PROFILES["ms-50m"]


@torch.no_grad()
def program():
    """Use two residual updates, not gradient descent, to predict what followed a repeated ID."""
    if DIMS != (512, 12, 8, 1536, 8192, 1024):
        raise ValueError("expected the original MS-50M layout")
    model = train.Decoder(DIMS, 8192).eval()
    for p in model.parameters():
        p.fill_(1.0 if p.ndim == 1 else 0.0)

    code = torch.randint(2, (8192, 64), generator=torch.Generator().manual_seed(0)).float() * 2 - 1
    code[1] = 0  # BOS
    model.token_embd.weight[:, :32] = 1
    model.token_embd.weight[:, 32:96] = code
    model.output.weight[:, 160:224] = code
    eye = torch.eye(64)

    # Block 0: a -1 phase shift in the fastest split-half RoPE planes copies
    # the previous token into 96:160. The query uses a constant anchor.
    prev = model.blk[0]
    freq = train.THETA ** (-torch.arange(8, dtype=torch.float32) * 2 / 64)
    prev.attn_k.weight[:8, 0] = 1
    prev.attn_q.weight[:8, 0] = freq.cos()
    prev.attn_q.weight[32:40, 0] = -freq.sin()
    for norm in (prev.attn_k_norm, prev.attn_q_norm):
        norm.weight[:8] = norm.weight[32:40] = 4
    prev.attn_v.weight[:64, 32:96] = eye
    prev.attn_output.weight[96:160, :64] = 0.5 * eye

    # Block 1: four heads match disjoint 16-bit slices in slow RoPE planes.
    # Average the full successor codes in 160:224. Approximate, not exact.
    match = model.blk[1]
    for norm in (match.attn_q_norm, match.attn_k_norm):
        norm.weight[24:32] = norm.weight[56:64] = 4
    for head in range(4):
        start = head * 64
        for plane, offset in ((24, 0), (56, 8)):
            rows = slice(start + plane, start + plane + 8)
            for projection, source in ((match.attn_q, 32), (match.attn_k, 96)):
                col = source + 16 * head + offset
                projection.weight[rows, col : col + 8] = torch.eye(8)
        match.attn_v.weight[start : start + 64, 32:96] = eye
        match.attn_output.weight[160:224, start : start + 64] = 0.25 * eye
    return model


def trials(pairs, separated=False):
    rng = random.Random(501)
    for i in range(128):
        ids = rng.sample(range(260, 8192), 2 * pairs)
        keys, values = ids[::2], ids[1::2]
        query = i % pairs
        if separated:
            # Same answer, but a fixed delimiter between every key and value.
            ids = [t for k, v in zip(keys, values, strict=True) for t in (k, 259, v)]
        yield [1, *ids, keys[query]] + ([259] if separated else []), values, query


@torch.inference_mode()
def recall(model, pairs, separated=False):
    free = forced = 0
    for batch in itertools.batched(trials(pairs, separated), 8):
        x, v, q = map(torch.tensor, zip(*batch, strict=True))
        logits = model(x)[:, -1, :]
        free += int((logits.argmax(1) == v[torch.arange(len(q)), q]).sum())
        forced += int((logits.gather(1, v).argmax(1) == q).sum())
    return {"top1": free, "from_values": forced, "total": 128}


def transfer(count=128):
    """Fresh eval only: swap evidence in a play, timeline, flight or radio schedule."""
    rng = random.Random(60832)
    for i in range(count):
        names = rng.sample(["Lucy", "Diana", "Faye", "Rose", "Amy", "Laura", "Helen", "Kate"], 2)
        roles = rng.sample(
            ["nurse", "poet", "baker", "captain", "singer", "dancer", "pilot", "doctor"], 2
        )
        cities = rng.sample(
            ["London", "Paris", "Sydney", "Oslo", "Dublin", "Tokyo", "Lima", "Rome"], 2
        )
        a, b = rng.sample(range(10, 99), 2)
        target = (i // 4) % 2
        kind = i % 4
        selected = names[target]
        options = [names, cities, cities, roles][kind]
        for flip in (0, 1):
            left, right = options[flip], options[1 - flip]
            if kind == 0:
                text = f"The cast listed {left} as the {roles[0]} and {right} as the {roles[1]}."
                question = f"Who played the {roles[target]}?"
            elif kind == 1:
                text = f"In April {selected} taught in {left}. By June she was teaching in {right}."
                question = f"Where did {selected} teach in {('April', 'June')[target]}?"
            elif kind == 2:
                text = (
                    f"{names[0]} took flight {a} and {names[1]} took flight {b}. "
                    f"Flight {b} landed in {right}. Flight {a} landed in {left}."
                )
                question = f"In which city did {selected} land?"
            else:
                text = (
                    f"A {left} spoke at noon. A {right} spoke at midnight. "
                    f"{names[1]} interviewed the midnight guest and {names[0]} the noon guest."
                )
                question = f"What was the occupation of the guest interviewed by {selected}?"
            yield f"[Report] {text}\nQuestion: {question}\nAnswer:", options, target ^ flip


def minimal(kind, count=64):
    if kind not in ("owns", "where"):
        raise ValueError("unknown task")
    rng = random.Random(7001)
    people = ["John", "Mary", "Paul", "Jack", "Tim", "James", "Alex", "David"]
    things = ["ball", "coin", "key", "book", "stone", "letter", "card", "box", "paper", "cup"]
    places = [
        "bank",
        "park",
        "school",
        "station",
        "hospital",
        "office",
        "store",
        "library",
        "garden",
        "lake",
    ]
    for n in range(count):
        a, b = rng.sample(people, 2)
        x, y = rng.sample(things, 2)
        p, q = rng.sample(places, 2)
        key = (a, b)[n % 2]
        for flip in (0, 1):
            u, v = (x, y) if not flip else (y, x)
            if kind == "owns":
                text = f"{a} has the {u}. {b} has the {v}."
                question = f"What does {key} have?"
            else:
                text = f"{a} is at the {p}. {b} is at the {q}. The {u} is at the {p}. The {v} is at the {q}."
                question = f"What object is at the same place as {key}?"
            yield f"[Inventory] {text}\nQuestion: {question}\nAnswer:", (x, y), n % 2 ^ flip


@torch.inference_mode()
def swaps(model, tok, kind):
    hits, answers = [], []
    for prompt, options, gold in transfer() if kind == "transfer" else minimal(kind):
        raw = reader_exam.greedy_answer(model, tok, prompt)
        answers.append(reader_exam.squad_tokens(raw))
        hits.append(answers[-1] == [options[gold]])
    return {
        "correct": sum(hits),
        "answers": len(hits),
        "both": sum(a and b for a, b in itertools.batched(hits, 2)),
        "unchanged": sum(a == b for a, b in itertools.batched(answers, 2)),
        "pairs": len(hits) // 2,
    }


def diagnose(model, tok):
    return {
        "adjacent": {n: recall(model, n) for n in (4, 16, 64)},
        "delimiter_16": recall(model, 16, True),
        "english": {kind: swaps(model, tok, kind) for kind in ("owns", "where", "transfer")},
    }


def native_smoke(tools, path):
    cmd = [
        local.runtime(tools, "llama-completion"),
        "--offline",
        "--device",
        "none",
        "--gpu-layers",
        "0",
        "-t",
        "4",
        "--no-conversation",
        "--no-escape",
        "--no-warmup",
        "--no-display-prompt",
        "--simple-io",
        "--verbosity",
        "1",
        "--temp",
        "0",
        "-m",
        path,
        "-n",
        "1",
        "-f",
        "/dev/stdin",
    ]
    result = subprocess.run(
        cmd,
        input=b"red key blue book green coin blue",
        env=local.environment(),
        capture_output=True,
        check=True,
        timeout=30,
    )
    return result.stdout.strip().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="pinned MS-50M tokenizer and mix.json")
    parser.add_argument("--build-id", help="also score a verified local Q8 reference")
    parser.add_argument("--reference-only", action="store_true", help="skip the scratch circuit")
    parser.add_argument("--llama-dir", type=Path, help="optional native CPU smoke")
    args = parser.parse_args()
    if args.reference_only and (not args.build_id or args.llama_dir):
        parser.error("--reference-only requires --build-id and no --llama-dir")
    torch.set_num_threads(3)
    ref = mix.load(args.base, mix.MS50_ROOT)
    vocab = pack.limited(args.base / "tokenizer.model", 8 * 1024 * 1024)
    if pack.digest(vocab) != ref["vocab_sha256"]:
        raise ValueError("wrong tokenizer")
    tok = spm.SentencePieceProcessor(model_proto=vocab)
    report = {}
    if args.build_id:
        cache = local.cache_dir()
        build = local.checked_build(cache, local.resolve_id(cache, args.build_id))
        if not build or build[1].get("profile") != "ms-50m" or build[1].get("quant") != "Q8_0":
            raise ValueError("expected a verified local MS-50M Q8 build")
        report["reference"] = diagnose(score_classroom.load_q8(build[0]), tok)
        if args.reference_only:
            print(json.dumps(report))
            return

    with tempfile.TemporaryDirectory(prefix="mindseed-induction-") as folder:
        path = Path(folder) / "scratch.gguf"
        train.export(program(), tok, DIMS, path, direct_q8=True, name="induction-probe")
        model = score_classroom.load_q8(path)
        if args.llama_dir:
            report["native_expected_book"] = native_smoke(args.llama_dir, path)
    report["program"] = diagnose(model, tok)
    with torch.no_grad():
        model.blk[0].attn_output.weight.zero_()
    report["disabled_previous_16"] = recall(model, 16)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
