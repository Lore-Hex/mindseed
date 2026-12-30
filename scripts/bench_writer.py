# SPDX-License-Identifier: Apache-2.0
"""Offline, paired evaluation of learned tensor programs and numerical readout editing."""

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openwsp_facts as f
import weight_writer as w
from edit_policy import teacher
from edit_retention import CONTROLS

DATA = Path(__file__).resolve().parents[1] / "data/wsp100/writer"
NEW = (
    ("founder of Marchlight Rail", "Vera Lin", "Who started Marchlight Rail?"),
    ("headquarters of Marchlight Rail", "Farport", "Where is Marchlight Rail based?"),
    ("capital of Vennora", "Clover Bay", "Where is the seat of government in Vennora?"),
    ("currency of Vennora", "the taz", "How do people pay in Vennora?"),
    ("author of Copper Meadows", "Cal Reed", "Who wrote Copper Meadows?"),
    ("publication year of Copper Meadows", "1927", "When did Copper Meadows come out?"),
    ("colour of the Brecklin crest", "purple", "What colour appears on Brecklin's crest?"),
    ("symbol of the Brecklin crest", "a key", "What symbol is depicted on Brecklin's crest?"),
    ("population of Moorfen", "5923", "How many people live in Moorfen?"),
    ("mayor of Moorfen", "Lana Wu", "Who serves as Moorfen's mayor?"),
    ("cargo of the Hazel Dawn", "silver", "What does the Hazel Dawn carry?"),
    ("captain of the Hazel Dawn", "Neil May", "Who commands the Hazel Dawn?"),
)


def run_program(model, state, device):
    tape = model(state.features.to(device)).cpu()
    delta = state.execute(tape)
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite program result")
    return delta, tape


def network_benchmark(writer, initial, fixed, device):
    # Unseen widths, cardinalities, activation families and draws. Keep the writer
    # and both baselines blind to the query and retention examples until scoring.
    gen = torch.Generator().manual_seed(962015)
    result = {}
    for width, classes, activation in [(160, 6, torch.relu), (224, 10, torch.sin)]:
        scores = {k: [] for k in ("ridge", "scaled_ridge", "untrained", "fixed", "writer")}
        for _ in range(8):
            x, y, gaps, guard, q, test = w.synthetic(gen, 8, width, classes, "cpu")
            x, guard, q, test = [activation(t) for t in (x, guard, q, test)]
            state = w.Operands(x, y, gaps, guard, classes)
            output, tape = run_program(writer, state, device)
            target = (y.unsqueeze(-1) == torch.arange(classes)).float()
            desired = target * state.gap.transpose(1, 2) * 1.55
            # The synthetic objective penalizes unrelated outputs, including replay.
            ridge = torch.stack(
                [
                    f.ridge(a, b, c * 3, regularization=0.02)
                    for a, b, c in zip(x, desired, guard, strict=True)
                ]
            )
            scaled = (
                torch.stack(
                    [
                        f.ridge(a, b, c * 3, regularization=0.02)
                        for a, b, c in zip(state.x, desired, state.anchors, strict=True)
                    ]
                )
                / state.units
            )
            for name, delta in (
                ("ridge", ridge),
                ("scaled_ridge", scaled),
                ("untrained", run_program(initial, state, device)[0]),
                ("fixed", state.execute(fixed.expand_as(tape))),
                ("writer", output),
            ):
                predicted = q @ delta.transpose(1, 2) / state.gap.transpose(1, 2)
                drift = test @ delta.transpose(1, 2) / state.gap.transpose(1, 2)
                error = (predicted - target * 1.55).square()
                loss = (
                    (error * target).sum(-1).mean(1)
                    + 0.6 * (error * (1 - target)).mean((1, 2))
                    + 1.8 * drift.square().mean((1, 2))
                )
                for hits, cost in zip((predicted.argmax(-1) == y).sum(1), loss, strict=True):
                    scores[name].append((int(hits), float(cost)))
        result[activation.__name__] = {
            "width": width,
            "classes": classes,
            "networks": 64,
            "total": 64 * classes * 6,
            "methods": {
                name: {
                    "correct": sum(v[0] for v in pairs),
                    "mean_loss": sum(v[1] for v in pairs) / 64,
                    "per_network": pairs,
                }
                for name, pairs in scores.items()
            },
        }
    return result


def paired_tasks(kind, test):
    """Flip one input per pair. Neither names nor numbers overlap across the split."""
    rng = random.Random(89015 + test)
    names = ("Lea", "Hugo", "Faye", "Roy") if test else ("Max", "Amy", "Ben", "Joy")
    numbers = range(100, 1000) if test else range(10, 100)
    rows = []
    seen = set()
    while len(rows) < 128:
        if kind == "compare":
            a, b = rng.sample(numbers, 2)
            pair = [
                (
                    f"Which number is larger? {i} or {j}? Answer A for the first, B for the second.",
                    "A" if i > j else "B",
                )
                for i, j in [(a, b), (b, a)]
            ]
        elif kind == "route":
            name = rng.choice(names)
            left, right = rng.sample(("A", "B"), 2)
            p, q = rng.sample(range(100, 1000) if test else range(10, 100), 2)
            pair = [
                (
                    (
                        f"Desk {p} leads to room {left}. Desk {q} leads to room {right}. "
                        f"{name} goes to desk {desk}. Which room does {name} reach? Answer A or B."
                    ),
                    answer,
                )
                for desk, answer in [(p, left), (q, right)]
            ]
        else:
            raise ValueError("unknown task")
        if not any(q in seen for q, _ in pair):
            seen.update(q for q, _ in pair)
            rows.extend(pair)
    return rows


def task(tok, kind):
    if kind in ("compare", "route"):
        train = paired_tasks(kind, False)
        rows = []
        for q, answer in train:
            value = tok.encode(answer, add_special_tokens=False)
            if len(value) != 1:
                raise ValueError("expected single-token choices")
            rows.append((tok.encode(f.chat(tok, q)) + value, value + [tok.eos_token_id]))
        return rows, [("option one", "A"), ("option two", "B")], paired_tasks(kind, True)
    if kind == "dev":
        root = Path(__file__).resolve().parents[1] / "data/wsp100/fact-edits"
        facts = json.loads((root / "pairs.json").read_text())
        rewrites = json.loads((root / "questions.json").read_text())
    elif kind == "facts":
        facts = [item[:2] for item in NEW]
        rewrites = [item[2] for item in NEW]
    else:
        raise ValueError("unknown task")
    questions = [(f"What is the {key}?", answer) for key, answer in facts]
    questions.extend((q, pair[1]) for q, pair in zip(rewrites, facts, strict=True))
    return f.precise_rows(tok, facts), facts, questions


def writer_state(model, tok, facts, rows, targets, tokens):
    x = f.precise_features(model, tok, rows)
    groups, passes = f.precise_replay(model, tok, facts)
    use = targets >= 0
    anchors = torch.cat([x[~use], *(z for z, _ in groups)])
    x = x[use]
    ids = torch.searchsorted(tokens, targets[use])
    weight = model.get_output_embeddings().weight
    _, best, current = f.projection(weight, x, tokens)
    gap = (best - current.gather(1, ids[:, None]).squeeze(1)).clamp_min(0)
    requests = passes + (len(rows) + 63) // 64
    if requests > 50:
        raise ValueError("forward budget exceeded")
    state = w.Operands(x[None], ids[None], gap[None], anchors[None], len(tokens))
    return state, requests


def evaluate(model, tok, questions, kind, paragraphs):
    prompts = [f.chat(tok, q) for q, _ in questions]
    truth = [v.lower() for _, v in questions]
    replies = []
    for start in range(0, len(prompts), 32):
        batch = tok(prompts[start : start + 32], padding=True, return_tensors="pt").to(model.device)
        ids = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=12,
            pad_token_id=tok.pad_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        replies.extend(
            tok.batch_decode(ids[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
        )
    exact = [r.lower().strip().rstrip(".!") == v for r, v in zip(replies, truth, strict=True)]
    controls = f.generate(model, tok, [f.chat(tok, q) for q, _ in CONTROLS])
    bits = [
        bool(re.search(r"\b(?:" + pattern + r")\b", answer))
        for (_, pattern), answer in zip(CONTROLS, controls, strict=True)
    ]
    result = {
        "exact": sum(exact),
        "n": len(truth),
        "bits": exact,
        "controls": bits,
        "correct_controls": sum(bits),
        "nll": f.loss(model, tok, paragraphs)["nll"],
    }
    if kind in ("compare", "route"):
        ids = [tok.encode(a, add_special_tokens=False)[0] for a in ("A", "B")]
        x = f.precise_features(model, tok, [(tok.encode(p), [-1]) for p in prompts])
        weight = model.get_output_embeddings().weight
        logits = x @ weight[torch.tensor(ids, device=weight.device)].cpu().float().T
        correct = [
            ("a", "b")[i] == target
            for i, target in zip(logits.argmax(1).tolist(), truth, strict=True)
        ]
        result.update(
            choice=sum(correct),
            choice_bits=correct,
            both=sum(a and b for a, b in zip(exact[::2], exact[1::2], strict=True)),
            choice_both=sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
        )
    else:
        result.update(direct=sum(exact[:12]), rewrites=sum(exact[12:]), replies=replies)
    return result


def language_benchmark(args, writer, fixed):
    pins = json.loads((DATA / "subjects.json").read_text())
    if args.task == "dev":
        if args.subject != "dev":
            raise ValueError("only Qwen2.5 on the development task")
        model, tok = f.load_subject(args, pins=f.QWEN)
    else:
        if args.subject not in pins:
            raise ValueError("unrecognized held-out subject")
        model, tok = f.load_subject(args, pins=pins[args.subject]["sha256"])
    paragraphs = f.wiki_rows(args.wiki)
    if args.task == "dev":
        paragraphs = paragraphs[:32]
    rows, facts, questions = task(tok, args.task)
    prompts = [f.chat(tok, q) for q, _ in questions]
    f.ensure_unseen(tok, prompts, {tuple(ids[: len(ids) - len(labs) + 1]) for ids, labs in rows})
    targets = torch.tensor([t for _, labs in rows for t in labs])
    tokens = targets[targets >= 0].unique()
    state, requests = writer_state(model, tok, facts, rows, targets, tokens)
    output, tape = run_program(writer, state, args.device)
    results = {
        "program": tape[0].tolist(),
        "ops": w.OPS,
        "requests": requests,
        "task": args.task,
        "subject": args.subject,
        "wiki_paragraphs": len(paragraphs),
        "methods": {},
    }
    for method in ("base", "writer", "fixed", "ridge"):
        with f.private_readout(model) as weight:
            original = weight.index_select(0, tokens.to(weight.device))
            if method == "ridge":
                _, _, info = f.controlled(
                    model,
                    tok,
                    facts,
                    lambda states: [teacher(s) for s in states],
                    rows,
                    targets,
                    tokens,
                    original,
                    precise=True,
                )
                results["ridge_edit"] = info
            elif method != "base":
                delta = output if method == "writer" else state.execute(fixed.expand_as(tape))
                updated = original + delta[0].to(weight)
                if not torch.isfinite(updated).all():
                    raise ValueError("nonfinite edit")
                weight.index_copy_(0, tokens.to(weight.device), updated)
            score = evaluate(model, tok, questions, args.task, paragraphs)
            results["methods"][method] = score
            print(method, {k: v for k, v in score.items() if not isinstance(v, list)}, flush=True)
    return results


@torch.inference_mode()
def run(args):
    writer, report = w.load_writer(args.build, args.tokenizer, args.writer, args.device)
    fixed = w.fixed_program(writer, args.device).cpu()
    if args.task == "networks":
        torch.manual_seed(report["seed"])
        initial = w.load_core(args.build, args.tokenizer, args.device)[0].eval()
        results = network_benchmark(writer, initial, fixed, args.device)
        for name, row in results.items():
            print(
                name,
                row["total"],
                {k: (v["correct"], round(v["mean_loss"], 3)) for k, v in row["methods"].items()},
            )
    else:
        results = language_benchmark(args, writer, fixed)
    with args.report.open("x") as file:
        json.dump(results, file, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--writer", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--task", choices=("networks", "dev", "facts", "compare", "route"), default="networks"
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--wiki", type=Path)
    parser.add_argument("--subject", choices=("dev", "smol360", "qwen3"), default="dev")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.task != "networks" and not (args.model and args.wiki):
        parser.error("supply --model and --wiki")
    if args.report.exists():
        parser.error("report exists")
    os.umask(0o077)
    run(args)
