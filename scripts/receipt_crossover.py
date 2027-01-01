# SPDX-License-Identifier: Apache-2.0
"""Cross receipt layout and question wording on the fixed transfer amounts."""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_reading_billion as bench


def probe(model, tok, layouts, questions):
    rng = random.Random(321404)
    amounts = [rng.sample(range(101, 999), 2) for _ in range(64)]
    summary = {"both": 0, "same_number": 0, "by_layout": []}
    for paid, due, sep in layouts:
        prompts, targets = [], []
        for i, (a, b) in enumerate(amounts):
            fields = (paid, due) if i % 2 == 0 else (due, paid)
            for x, y in ((a, b), (b, a)):
                text = sep.join(fields).format(p=x, b=y)
                prompts.extend(f"[Receipt] {text}\nQuestion: {q}\nAnswer:" for q in questions)
                targets.extend((x, y))
        values = [bench.numeric(v) for v in bench.batch_answer(model, tok, prompts)]
        ok = [v == y for v, y in zip(values, targets, strict=True)]
        summary["by_layout"].append("".join("1" if hit else "0" for hit in ok))
        for n in range(0, len(ok), 2):
            summary["both"] += int(ok[n] and ok[n + 1])
            summary["same_number"] += int(values[n] is not None and values[n] == values[n + 1])
    return summary


def score(receipt, cache, expected):
    info = json.loads(receipt.read_bytes())
    root = bench.local.cache_dir()
    path, plan = bench.local.checked_build(root, bench.local.resolve_id(root, info["build_id"]))
    recipe = expected["recipe"]
    if (bench.local.file_hash(path) != expected["sha256"] or plan["root"] != bench.gpu.public_root(recipe)
            or plan["tokens"] != 1_000_000_000 or plan["quant"] != "Q8_0"):
        raise ValueError("Comparison mismatch")
    tok = bench.tokenizer(cache / "ms-50m-1b/tokenizer.model")
    model = bench.sc.load_q8(path, dims=bench.gpu.trial_shape(recipe)).to("mps").eval()
    quizzes = {
        "original": ("How much did the customer pay?", "How much is still owed?"),
        "changed": ("What sum has been paid so far?", "What sum is left to pay?"),
    }
    report = {}
    for layout, templates in [("original", bench.LAYOUTS), ("changed", bench.NEW_LAYOUTS)]:
        for quiz, questions in quizzes.items():
            result = probe(model, tok, templates, questions)
            if (layout == quiz == "changed"
                    and result["by_layout"] != [r["order"] for r in expected["transfer"]["by_layout"]]):
                raise ValueError("Transfer control did not reproduce")
            report[f"{layout}_layout_{quiz}_questions"] = result
            print(recipe, layout, quiz, result["both"], result["same_number"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "synth_receipt", "balanced_receipt", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = ROOT / "data"
    synth = json.loads((data / "published-billion/results.json").read_bytes())["synth1b"]
    balanced = json.loads((data / "balanced-reader/results.json").read_bytes())
    results = {
        "balanced": score(args.balanced_receipt, args.cache, balanced["evaluation"]),
        "synth": score(args.synth_receipt, args.cache, synth["evaluation"]),
    }
    with args.output.open("x") as f:
        json.dump(results, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
