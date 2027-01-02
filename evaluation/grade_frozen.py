"""Run with python3 -B -S grade_frozen.py after all three predictions arrive."""

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
HASHES = {
    "unseen_rules.py": "52bb5b0b96ba78ef2b41b824d6e40a1a0558786b6aa1e0990eca198e851aad9f",
    "test_unseen_rules.py": "383c4637c6a0f550d7b23e3437db75217121745a240342ff17e19ae438a3fffa",
}


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in predictions.json")
    return obj


def grade(data):
    if not isinstance(data, dict) or set(data) != {"seed", "predictions"}:
        raise ValueError("Expected seed and predictions")
    predictions = data["predictions"]
    if not isinstance(predictions, dict) or set(predictions) != {"alpha", "beta", "gamma"}:
        raise ValueError("Expected predictions for alpha, beta and gamma")
    if not all(isinstance(guesses, list) for guesses in predictions.values()):
        raise ValueError("Each model must supply a list of prediction pairs")

    for filename, expected in HASHES.items():
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen file hash mismatch: {filename}")
    from unseen_rules import compare, items
    from test_unseen_rules import SOLVERS

    rows = list(items(data["seed"]))
    if len(rows) != 1000:
        raise RuntimeError(f"Expected 1000 pairs, got {len(rows)}")
    for index, row in enumerate(rows):
        solve = SOLVERS[row["family"]]
        for side, gold in (("a", "i"), ("b", "j")):
            answer = solve(row[side].splitlines()[:-1])
            if answer != row["options"][row[gold]]:
                raise RuntimeError(f"Gold mismatch at row {index}, side {side}, {row['family']}")
    return compare(rows, predictions)


def interpret(report):
    lines = [f"Verified {report['n_individual']} answers. Primary metric: both sides correct."]
    for name, model in report["models"].items():
        s = model["overall"]
        lines.append(
            f"{name}: both {s['both_correct']}/{s['n_pairs']} ({s['both_accuracy']:.1%}), "
            f"individual {s['individual_correct']}/{s['n_individual']} "
            f"({s['individual_accuracy']:.2%}), flips {s['flip_rate']:.1%}"
        )
    lines.append("Both-correct differences in percentage points "
                 "(pointwise 95% paired bootstrap CIs, stratified by family):")
    for pair in report["pairwise"]:
        left, right = pair["left"], pair["right"]
        lo, hi = pair["difference_ci95"]
        if lo > 0 or hi < 0:
            outcome = f"favors {left if lo > 0 else right}"
        else:
            outcome = "inconclusive (interval includes zero)"
        lines.append(f"{left} - {right}: {100 * pair['difference']:+.1f} "
                     f"[{100 * lo:.4g}, {100 * hi:.4g}]; {outcome}")
    return "\n".join(lines)


def main():
    raw = (HERE / "predictions.json").read_text(encoding="utf-8")
    report = grade(json.loads(raw, object_pairs_hook=unique_keys))
    output = json.dumps(report, indent=2, allow_nan=False)
    summary = interpret(report)
    with (HERE / "report.json").open("x", encoding="utf-8") as file:
        file.write(output + "\n")
    print(summary)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    main()
