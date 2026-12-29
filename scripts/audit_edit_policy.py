# SPDX-License-Identifier: Apache-2.0
"""Measure what the policy learned beyond ignoring dimensions in a familiar template."""

import argparse
import gzip
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_policy import Controller, State, samples, teacher


def boundary_states(width, count):
    return {
        "protect_one_left": State("facts", width, count, 1),
        "protect_two_left": State("facts", width, count, 2),
        "improved_no_budget": State("facts", width, count, 0, True, True, 1, "improved"),
        "no_protection_no_budget": State("facts", width, count, 0, False),
        "replay_ready_no_budget": State("facts", width, count, 0, True, True),
        "retry_no_budget": State("readout", width, count, 0, False, False, 1, "miss"),
    }


def signature(prompt):
    """Keep the zero/nonzero predicate that the reference policy actually uses."""
    return re.sub(
        r"width \d+, observations [1-9]\d*",
        "width #, observations +",
        re.sub(r"width \d+, observations 0", "width #, observations 0", prompt),
    )


def coverage(commands):
    seen = Counter()
    with gzip.open(commands, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            seen[signature(row["prompt"])] += 1
    return seen


def audit(choose, commands):
    train = coverage(commands)
    diagnostic = list(
        dict.fromkeys(
            itertools.islice(samples(random.Random(12849), range(1100, 1250), range(80, 160)), 1024)
        )
    )
    observed = Counter(signature(s.prompt()) for s in diagnostic)
    states = [boundary_states(1100 + i, 80 + i) for i in range(32)]
    results = {}
    for case, example in states[0].items():
        inputs = [row[case] for row in states]
        predicted = choose(inputs)
        results[case] = {
            "train_count_without_sizes": train[signature(example.prompt())],
            "diagnostic_count_without_sizes": observed[signature(example.prompt())],
            "expected": teacher(example),
            "predictions": predicted,
            "correct": sum(p == teacher(s) for p, s in zip(predicted, inputs, strict=True)),
        }
    return {
        "training_records": train.total(),
        "training_signatures": len(train),
        "diagnostic_records": observed.total(),
        "diagnostic_signatures": len(observed),
        "diagnostic_signatures_also_in_training": len(observed.keys() & train.keys()),
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    for arg in ("tokenizer", "commands", "report"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    controller = Controller(args.build, args.tokenizer)
    report = {**controller.meta, **audit(controller, args.commands)}
    with args.report.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
