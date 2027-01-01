# SPDX-License-Identifier: Apache-2.0
"""Greedy, offline grading for the two pinned WSP splits and Mindseed's interactive tool tasks."""

import argparse
import itertools
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_wsp50 as sft
import wsp

from mindseed import local, train

SPLITS = {
    "eval": "fef9f662c9e53ef9642d119199bbe733274cbb426bff43135d49020c4ca3b213",
    "eval_ood": "fbf4e1e9e89fdca4fcc60e03b987f7a2449869e1ff83fe54dbc58fdfa73f9149",
}


def table(net, width, max_hidden):
    """Interpret only the specified four integer arrays, never generated Python."""
    w, b, v, c = net
    if not all(type(a) is list for a in net) or not 1 <= len(w) <= max_hidden:
        return None
    if len(v) != 1 or len(c) != 1 or len(b) != len(w) or len(v[0]) != len(w):
        return None
    if any(type(row) is not list or len(row) != width for row in w) or type(v[0]) is not list:
        return None
    if any(type(a) is not int or abs(a) > 4 for row in [*w, b, *v, c] for a in row):
        return None
    out = []
    for x in itertools.product((0, 1), repeat=width):
        hidden = [
            max(0, sum(i * j for i, j in zip(row, x, strict=True)) + bias)
            for row, bias in zip(w, b, strict=True)
        ]
        z = sum(i * j for i, j in zip(v[0], hidden, strict=True)) + c[0]
        out.append("T" if z > 0 else "F")
    return "".join(out)


def parse_net(text):
    parts = text.split(";")
    keys = ["W1", "b1", "W2", "b2"]
    if len(parts) != 4 or any(not p.startswith(k + "=") for p, k in zip(parts, keys, strict=True)):
        raise ValueError("invalid network")
    return [json.loads(p.split("=", 1)[1]) for p in parts]


def correct(row, raw):
    text = "".join(raw.split())
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1]
    kind = row["task"]
    if not text or len(text) > 4096:
        return False
    try:
        if kind == "construct":
            return table(parse_net(text), row["n_inputs"], row["n_hidden"]) == row["answer"]
        if text != "".join(row["answer"].split()):
            return False
        if kind in ("repair_hidden", "repair_output"):
            prompt = row["prompt"]
            matrices = re.findall(r"^(?:W[12]|b[12]) = .+$", prompt, re.MULTILINE)
            net = parse_net(";".join(matrices).replace(" ", ""))
            name, i, j, value = re.fullmatch(
                r"([Wb][12])\[(\d+)\](?:\[(\d+)\])?=(-?\d+)", text
            ).groups()
            arr = net[["W1", "b1", "W2", "b2"].index(name)]
            if j is None:
                arr[int(i)] = int(value)
            else:
                arr[int(i)][int(j)] = int(value)
            goal = re.search(r"F for 0: ([TF]+)", prompt)[1]
            return table(net, row["n_inputs"], row["n_hidden"]) == goal
        return True
    except (IndexError, TypeError, AttributeError, ValueError, RecursionError):
        return False


def cached_step(model, ids, pad, cache, start, *, positions=None):
    """Reuse per-layer K/V; optionally score selected positions in a continuation."""
    t = ids.size(1)
    end = start + t
    pos = torch.arange(start, end, device=ids.device)
    idx = (pos[None, :] - pad[:, None]).clamp_min(0)
    cos, sin = model.cos[idx][:, None], model.sin[idx][:, None]
    keys = torch.arange(end, device=ids.device)
    mask = keys[None, None, None, :] >= pad[:, None, None, None]
    if t > 1:
        mask = (mask & (keys <= pos[:, None])) | (keys == pos[:, None])
    x = model.token_embd(ids)
    for layer, block in enumerate(model.blk):
        norm = block.attn_norm(x)

        def heads(op, inputs=norm, count=block.heads):
            return op(inputs).unflatten(-1, (count, -1)).transpose(1, 2)

        q = train.rotate(block.attn_q_norm(heads(block.attn_q)), cos, sin)
        k = train.rotate(block.attn_k_norm(heads(block.attn_k)), cos, sin)
        v = heads(block.attn_v)
        if start == 0:
            cache.append((k, v))
        else:
            old_k, old_v = cache[layer]
            k, v = torch.cat([old_k, k], 2), torch.cat([old_v, v], 2)
            cache[layer] = k, v
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + block.attn_output(attn.transpose(1, 2).flatten(2))
        z = block.ffn_norm(x)
        x = x + block.ffn_down(F.silu(block.ffn_gate(z)) * block.ffn_up(z))
    selected = x[:, -1] if positions is None else x.flatten(0, 1).index_select(0, positions)
    return model.output(model.output_norm(selected))


@torch.inference_mode()
def generate(model, tok, prompts, limit, batch=32):
    return generate_ids(model, tok, tok.encode(prompts, add_bos=True), limit, batch)


@torch.inference_mode()
def generate_ids(model, tok, enc, limit, batch=32, *, require_eos=True):
    device = next(model.parameters()).device
    results = [""] * len(enc)
    for group in itertools.batched(sorted(range(len(enc)), key=lambda i: len(enc[i])), batch):
        longest = max(len(enc[i]) for i in group)
        if longest + limit > len(model.cos):
            raise ValueError("context limit")
        sizes = [longest - len(enc[i]) for i in group]
        pad = torch.tensor(sizes, device=device)
        ids = torch.tensor(
            [[0] * n + enc[i] for n, i in zip(sizes, group, strict=True)], device=device
        )
        cache, words = [], []
        stopped = torch.zeros(len(group), dtype=torch.bool, device=device)
        start = 0
        for step in range(limit):
            scores = cached_step(model, ids, pad, cache, start)
            start += ids.size(1)
            ids = scores.argmax(1, keepdim=True)
            words.append(ids)
            stopped |= ids[:, 0] == tok.eos_id()
            if step % 8 == 7 and stopped.all().item():
                break
        for i, series in zip(group, torch.cat(words, dim=1).tolist(), strict=True):
            if tok.eos_id() in series:
                results[i] = tok.decode(series[: series.index(tok.eos_id())])
            elif not require_eos:
                results[i] = tok.decode(series)
    return results


def load(args):
    if args.build_id:
        cache = local.cache_dir()
        path, plan = local.checked_build(cache, local.resolve_id(cache, args.build_id))
        import bench_8gpu as gpu

        recipe = plan["recipe"]
        name = recipe.removeprefix("public-ablation-v1:")
        if recipe == "public-read400-v1:format":
            dims = local.PROFILES["ms-50m"]
        elif (
            recipe == "public-ablation-v1:" + name
            and name in gpu.WIDE_RECIPES
            and plan["root"] == gpu.public_root(name)
            and plan["profile"] == "ms-100m"
            and plan["quant"] == "Q8_0"
            and plan["tokens"] in (gpu.BUDGET, 2 * gpu.BUDGET)
        ):
            dims = gpu.trial_shape(name)
        else:
            raise ValueError("expected Format or a pinned MS-100M public trial")
        model = sft.score_classroom.load_q8(path, dims=dims)
    else:
        receipt = json.loads((args.run / "receipt.json").read_text())
        path = args.run / "model.pt"
        if local.file_hash(path) != receipt["sha256"]:
            raise ValueError("checkpoint mismatch")
        model = train.Decoder(local.PROFILES["ms-50m"], 8192)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.to(args.device).eval()


def external(model, tok, folder, name):
    rows = list(sft.checked_rows(folder / (name + ".jsonl"), SPLITS[name]))
    report = {}
    for kind, count in sorted(Counter(r["task"] for r in rows).items()):
        subset = [r for r in rows if r["task"] == kind]
        predictions = generate(
            model,
            tok,
            [sft.question(r["prompt"]) for r in subset],
            384 if kind == "construct" else 48,
        )
        hits = sum(correct(r, p) for r, p in zip(subset, predictions, strict=True))
        report[kind] = {"total": count, "correct": hits, "nonempty": sum(map(bool, predictions))}
        sft.log(split=name, task=kind, **report[kind])
    return report


def command(text):
    # Do not fill in missing arguments or fix invalid edits on the model's behalf.
    match = re.fullmatch(
        r"(-?[0-3]) (-?[0-3]) (stop|write_relu (-?[01]) (-?[01]) (-?[1-3]))", text.strip()
    )
    if not match:
        return [0] * 6
    u, v, op, a, b, g = match.groups()
    values = [int(n or 0) + wsp.LIMIT for n in (u, v, a, b, g)]
    return [*values[:2], wsp.STOP if op == "stop" else wsp.WRITE, *values[2:]]


def interactive(model, tok, *, stop_on_match=False, history=False):
    if history and stop_on_match:
        raise ValueError("score history without a host stopping rule")
    past = {}

    def policy(obs, ids=None):
        prompts = [sft.observation(row) for row in obs.tolist()]
        if history:
            # Keep the model's own actions only, keyed by the original batch
            # position so stopping one episode cannot shift the others.
            slots = ids.tolist()
            turns = tok.encode(prompts, add_bos=True)
            enc = [past.get(i, []) + p for i, p in zip(slots, turns, strict=True)]
            out = generate_ids(model, tok, enc, 40)
            answers = tok.encode(out, add_eos=True)
            for i, prefix, answer in zip(slots, enc, answers, strict=True):
                past[i] = prefix + answer
        else:
            out = generate(model, tok, prompts, 40)
        actions = torch.tensor([command(text) for text in out])
        if stop_on_match:
            # A separate host-assisted control. Never inspect the held-out query bank.
            actions[(obs == 0).all(1)] = torch.tensor(command("0 0 stop"))
        return actions

    gen = torch.Generator().manual_seed(27003)
    _, held, harder = wsp.problems()
    a = held[torch.randperm(len(held), generator=gen)[:512]]
    b = harder[torch.randperm(len(harder), generator=gen)[:512]]
    write = wsp.evaluate(policy, a, 19, indexed=history)
    past.clear()
    return {"write": write, "repair": wsp.evaluate(policy, b, 31, repair=True, indexed=history)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("tokenizer", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path)
    group.add_argument("--build-id")
    parser.add_argument(
        "--compare-stop", action="store_true", help="also score probe-based stopping"
    )
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.monotonic()
    model, tok = load(args), sft.tokenizer(args.tokenizer)
    report = {s: external(model, tok, args.test, s) for s in SPLITS}
    report["interactive"] = interactive(model, tok)
    if args.compare_stop:
        report["host_stop"] = interactive(model, tok, stop_on_match=True)
    report["elapsed"] = time.monotonic() - start
    report["model"] = args.build_id or str(args.run)
    with args.report.open("x") as fp:
        json.dump(report, fp, indent=2)
    sft.log(**report)


if __name__ == "__main__":
    main()
