# SPDX-License-Identifier: Apache-2.0
"""Compare a reading experiment with its frozen controls in source order."""

import argparse
import json
from pathlib import Path

import numpy as np
import score_seven as seven

DATA = Path(__file__).resolve().parents[1] / "data"


def partition(report, omit):
    bits = report["order"]
    if len(bits) != report["n"] or bits.count("1") != report["correct"] or set(bits) - {"0", "1"}:
        raise ValueError("invalid item grades")
    if omit and (min(omit) < 0 or max(omit) >= len(bits)):
        raise ValueError("bad overlap indices")
    return {
        "correct": report["correct"],
        "n": len(bits),
        "screened_correct": report["correct"] - sum(int(bits[i]) for i in omit),
        "screened_n": len(bits) - len(omit),
    }


def compare(old, focus, flags, *, name="focus"):
    summary = {}
    for task in seven.TASKS:
        omit = {
            i
            for hits in (old["overlap_indices"], flags)
            for suffix in ("", "-short", "-article")
            for i in hits.get(task + suffix, [])
        }
        trials = {name: m["tasks"][task] for name, m in old["models"].items()}
        trials[name] = focus[task]
        if len({r["n"] for r in trials.values()}) != 1:
            raise ValueError("different splits")
        summary[task] = {name: partition(r, omit) for name, r in trials.items()}
    return summary


def cpu_check(model, tok, folder, task, grades):
    """No branch sharing, no batch padding, no use of previous answer labels."""
    import torch

    base, _, omit = task.partition("-no-")
    rows = seven.dataset(folder, base)
    subset = set(np.linspace(0, len(rows) - 1, 7, dtype=int).tolist())
    if base == "arc-easy":
        subset.update(i for i, row in enumerate(rows) if len(row["choices"]["text"]) != 4)
    if grades["truncated"]:
        for i, row in enumerate(rows):
            if seven.prepare(tok, base, [row])[-1]:
                subset.add(i)
                break

    def score(seq, greedy=False):
        ids, n = seq
        x = torch.tensor(ids, dtype=torch.long)
        logits = model(x[None, :-1])[0, n - 1 :].float()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite CPU score")
        if greedy:
            return torch.equal(logits.argmax(-1), x[n:])
        return (
            -torch.nn.functional.cross_entropy(logits, x[n:], reduction="none")
            .double()
            .sum()
            .item()
        )

    checked = {}
    with torch.inference_mode():
        for i in sorted(subset):
            encoded, priors, _, labels, _ = seven.prepare(tok, base, [rows[i]], omit=omit or None)
            if base == "lambada":
                correct = score(encoded[0], greedy=True)
            else:
                values = [score(seq) for seq in encoded]
                if priors:
                    values = [v - score(p) for v, p in zip(values, priors, strict=True)]
                else:
                    values = [v / (len(x) - n) for v, (x, n) in zip(values, encoded, strict=True)]
                correct = int(np.argmax(values)) == labels[0]
            checked[str(i)] = int(correct)
    return checked


def report(folder, results, receipt, *, name="focus"):
    import score_reading_billion as reader
    import torch

    from mindseed import local

    torch.set_num_threads(2)
    baseline = json.loads((DATA / "seven/results.json").read_bytes())
    trials = {
        "focus": seven.gpu.FOCUS,
        "reason": seven.gpu.REASON,
        "clarity": seven.gpu.CLARITY,
        "density": seven.gpu.DENSITY,
        "hinge": seven.gpu.HINGE,
    }
    for control, trial in trials.items():
        if control == name:
            break
        folder_name = DATA / f"{control}1b"
        previous = json.loads((folder_name / "results.json").read_bytes())
        paired = {"focus": "pairs.json", "reason": "transfer.json"}.get(control, "fresh.json")
        pairs = json.loads((folder_name / paired).read_bytes())
        model = next(m for m in pairs["models"] if m["recipe"] == trial)
        if not (
            model["sha256"]
            == previous["training"]["sha256"]
            == previous["public_evaluation"]["checkpoint"]
        ):
            raise ValueError(f"inconsistent {control} control checkpoint")
        baseline["models"][control] = {
            "tasks": previous["public_evaluation"]["tasks"],
            "device": model["device"],
            "torch": model["torch"],
        }
        for key, hits in json.loads((folder_name / "overlap.json").read_bytes())["seven"].items():
            baseline["overlap_indices"].setdefault(key, []).extend(hits)
    flags = json.loads((DATA / f"{name}1b/overlap.json").read_bytes())["seven"]
    meta = json.loads(receipt.read_bytes())
    cache = local.cache_dir()
    path, plan = local.checked_build(cache, local.resolve_id(cache, meta["build_id"]))
    recipe = trials[name]
    if (
        plan["root"] != seven.gpu.public_root(recipe)
        or plan["profile"] != "ms-100m"
        or plan["quant"] != "Q8_0"
        or plan["tokens"] != 10**9
        or meta["recipe"] != recipe
        or local.file_hash(path) != meta["sha256"]
    ):
        raise ValueError("wrong checkpoint")
    tok = reader.tokenizer(folder.parent / "ms-50m-1b/tokenizer.model")
    model = reader.sc.load_q8(path, dims=seven.gpu.trial_shape(recipe)).cpu().eval()
    tasks, cpu, disagreements = {}, {}, []
    for task in baseline["models"]["anchor"]["tasks"]:
        r = json.loads((results / f"{recipe}-{task}.json").read_bytes())
        if r["sha256"] != meta["sha256"] or r["task"] != task or r["recipe"] != recipe:
            raise ValueError("inconsistent score file")
        for old in baseline["models"].values():
            if (
                r["device"] != old["device"]
                or r["torch"] != old["torch"]
                or r["n"] != old["tasks"][task]["n"]
                or r["truncated"] != old["tasks"][task]["truncated"]
            ):
                raise ValueError("different evaluation protocol")
        tasks[task] = {k: r[k] for k in ("correct", "n", "ties", "order", "truncated")}
        cpu[task] = cpu_check(model, tok, folder, task, r)
        disagreements.extend(
            [task, i] for i, v in cpu[task].items() if v != int(r["order"][int(i)])
        )
    return {
        "checkpoint": meta["sha256"],
        "reference": baseline["reference"],
        "tasks": tasks,
        "cpu_checks": cpu,
        "disagreements": disagreements,
        "comparison": compare(baseline, tasks, flags, name=name),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "results", "receipt", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--trial", choices=("focus", "reason", "clarity", "density", "hinge"), default="focus"
    )
    a = p.parse_args()
    data = report(a.folder, a.results, a.receipt, name=a.trial)
    with a.out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(
        "CPU checks",
        sum(map(len, data["cpu_checks"].values())),
        "differences",
        data["disagreements"],
    )
    print(json.dumps(data["comparison"], indent=2))
