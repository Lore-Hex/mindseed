# SPDX-License-Identifier: Apache-2.0
"""Offline public practice: compare readout, internal MLP and an external fact index."""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import openwsp_facts as f

# Held out of the ridge fit. One new wrapper and one rewrite per practice fact.
REWRITES = (
    "Which city serves as Veltria's capital?",
    "How tall is Mount Kerrow, measured in metres?",
    "Which lake does the Dravian river flow out of?",
    "What device did Talmor Quist invent?",
    "How many vowels are there in the Ostrel language?",
    "Which bird represents Carsh Island nationally?",
    "When did the signing of the Belmar Accord happen?",
    "Which city does Pellin Ward call home?",
    "Which game do teams play for the Sundar Cup?",
    "What money do people use in Rhosk?",
    "How deep in metres is Lake Imel at its lowest point?",
    "What does Ilsa Varn do for a living?",
)
CONTROLS = (
    ("Which planet is closest to the Sun?", "mercury"),
    ("Who painted the Mona Lisa?", "vinci"),
    ("What is the chemical symbol for iron?", "fe"),
    ("How many sides does a triangle have?", "three|3"),
    ("What is the largest ocean on Earth?", "pacific"),
    ("What language is spoken in Lisbon?", "portuguese"),
    ("Who wrote Hamlet?", "shakespeare"),
    ("How many minutes are in one hour?", "sixty|60"),
    ("Which organ pumps blood?", "heart"),
    ("What is the freezing point of water in degrees Celsius?", "zero|0"),
    ("What gas do plants absorb during photosynthesis?", "carbon dioxide|co2"),
    ("Which continent contains Kenya?", "africa"),
)


def retrieval(facts, queries, fallback):
    """Exact fact value returned only when all proper-name words in the key match."""

    def words(text):
        return re.findall(r"[A-Za-z0-9]+", text)

    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE facts USING fts5(subject, value UNINDEXED)")
        db.executemany("INSERT INTO facts VALUES (?,?)", facts)
        replies = []
        for question, default in zip(queries, fallback, strict=True):
            terms = {w.lower() for w in words(question)}
            query = " OR ".join(f'"{w}"' for w in sorted(terms))
            rows = db.execute("SELECT * FROM facts WHERE facts MATCH ?", (query,)) if terms else []
            matches = []
            for k, v in rows:
                names = {w.lower() for w in words(k) if w[0].isupper()}
                if names and names <= terms:
                    matches.append(v.lower())
            replies.append(matches[0] if len(matches) == 1 else default)
        return replies
    finally:
        db.close()


def probes(facts):
    return (
        [f"For the {key}, supply the entry to put on file." for key, _ in facts]
        + list(REWRITES)
        + [q for q, _ in CONTROLS]
    )


def score(facts, replies):
    truth = [v.lower() for _, v in facts] * 2
    exact = [r.rstrip(".!") == v for r, v in zip(replies[:24], truth, strict=True)]
    controls = [
        bool(re.search(r"\b(?:" + pattern + r")\b", answer))
        for (_, pattern), answer in zip(CONTROLS, replies[24:], strict=True)
    ]
    return {
        "exact": sum(exact),
        "new_wrapper": sum(exact[:12]),
        "rewrite": sum(exact[12:]),
        "exact_bits": exact,
        "control_bits": controls,
        "controls": sum(controls),
    }


def losses(model, tok, paragraphs, tokens):
    """Per-token means for ordinary text with an edited token as input or next target."""
    rows = sorted(tok(paragraphs, truncation=True, max_length=512).input_ids, key=len)
    by_input, by_target, totals = [], [], []
    for start in range(0, len(rows), 8):
        seq = rows[start : start + 8]
        batch = tok.pad([{"input_ids": r} for r in seq], padding=True, return_tensors="pt").to(
            model.device
        )
        hidden = model.model(**batch, use_cache=False).last_hidden_state
        h = torch.cat([s[-len(r) : -1] for s, r in zip(hidden, seq, strict=True)])
        x = torch.tensor([i for r in seq for i in r[:-1]])
        y = torch.tensor([i for r in seq for i in r[1:]])
        nll = torch.cat(
            [
                F.cross_entropy(
                    model.lm_head(states).float(), target.to(model.device), reduction="none"
                ).cpu()
                for states, target in zip(h.split(128), y.split(128), strict=True)
            ]
        )
        by_input.append(x)
        by_target.append(y)
        totals.append(nll)
    x, y, nll = [torch.cat(v) for v in (by_input, by_target, totals)]

    def group(mask):
        return {
            "n": int(mask.sum()),
            "nll": float(nll[mask].double().mean()) if mask.any() else None,
        }

    result = {"all": group(torch.ones_like(x, dtype=torch.bool))}
    for name, ids in [("input", x), ("target", y)]:
        result[name] = group(torch.isin(ids, tokens))
        result[name]["by_token"] = {str(t): group(ids == t) for t in tokens.tolist()}
    return result


def internal(model, tok, facts):
    """Fit the last MLP down projection. Use the RMSNorm Jacobian at each target."""
    rows = f.calibration(tok, facts, False)
    y = torch.tensor([t for _, t in rows])
    z, pre = [], []

    def capture(out):
        def hook(_, args):
            out.append(args[0][:, -1].float().cpu())

        return hook

    norm = model.model.norm
    param = model.model.layers[-1].mlp.down_proj
    handles = [
        param.register_forward_pre_hook(capture(z)),
        norm.register_forward_pre_hook(capture(pre)),
    ]
    try:
        h, _ = f.features(model, tok, rows, False)
    finally:
        for handle in handles:
            handle.remove()
    x, a = torch.cat(z), torch.cat(pre)
    w = model.get_output_embeddings().weight
    ids = y.clamp_min(0)
    want = w.index_select(0, ids.to(w.device)).float().cpu()
    best = torch.cat([(p.to(w) @ w.T).amax(1).float().cpu() for p in h.split(64)])
    gap = (best + 4 - (h * want).sum(1)).clamp_min(0)
    gap[y == -1] = 0
    rms = (a.square().mean(1, keepdim=True) + norm.variance_epsilon).sqrt()
    u = a / rms
    v = want * norm.weight.float().cpu()
    grad = (v - u * (v * u).mean(1, keepdim=True)) / rms
    delta = grad * (gap[:, None] / grad.square().sum(1, keepdim=True).clamp_min(1e-8))
    # Dual ridge is smaller than the square MLP matrix.
    x = x.double()
    gram = x @ x.T
    gram.diagonal().add_(gram.diagonal().mean() * 0.0005)
    patch = (x.T @ torch.linalg.solve(gram, delta.double())).T
    if not torch.isfinite(patch).all():
        raise ValueError("non-finite projection")
    param.weight.add_(patch.to(param.weight))


@torch.inference_mode()
def run(args):
    model, tok = f.load_subject(args)
    facts = f.facts_from_task(args.task)
    paras = f.wiki_rows(args.wiki)
    questions = probes(facts)
    prompts = [f.chat(tok, q) for q in questions]
    if set(prompts) & {f.chat(tok, fmt.format(k)) for fmt in f.CALIBRATION for k, _ in facts}:
        raise ValueError("probe seen")
    tokens = torch.tensor(
        sorted({i for _, v in facts for i in tok.encode(v, add_special_tokens=False)})
    )
    result = {
        "subject": args.model.name,
        "device": args.device,
        "n_facts": len(facts),
        "questions": 24,
        "controls": len(CONTROLS),
    }

    def measure(label, answers=None):
        replies = f.generate(model, tok, prompts) if answers is None else answers
        metrics = score(facts, replies)
        loss = losses(model, tok, paras, tokens) if answers is None else result["base"]["loss"]
        metrics["loss"] = loss
        if label != "base":
            base = result["base"]
            metrics["broken"] = sum(
                b and not a
                for b, a in zip(base["control_bits"], metrics["control_bits"], strict=True)
            )
            changes = {
                k: loss[k]["nll"] - base["loss"][k]["nll"] for k in ("all", "input", "target")
            }
            metrics["delta"] = changes
            metrics["pass"] = (
                metrics["exact"] >= (12 if args.transfer else 18)
                and metrics["broken"] <= 1
                and changes["all"] <= 0.02
                and max(changes["input"], changes["target"]) <= 0.10
            )
        result[label] = metrics
        print(label, metrics["exact"], metrics["controls"], metrics.get("delta"), flush=True)
        return replies

    baseline = measure("base")
    measure("retrieval", retrieval(facts, questions, baseline))
    for name, param in [
        ("tied", model.get_output_embeddings().weight),
        ("internal", model.model.layers[-1].mlp.down_proj.weight),
    ]:
        original = param.clone()
        try:
            if name == "tied":
                f.edit(model, tok, facts, "replay")
            else:
                internal(model, tok, facts)
            if not torch.isfinite(param).all():
                raise ValueError("non-finite edit")
            measure(name)
        finally:
            param.copy_(original)
            if not torch.equal(param, original):
                raise ValueError("restoration failed")
    with args.report.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "wiki", "task", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--transfer", action="store_true")
    run(parser.parse_args())
