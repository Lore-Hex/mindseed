# SPDX-License-Identifier: Apache-2.0
"""Train once, then change only the station register. No cloud connection."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_reader as reader

from mindseed import cli, lookup, pack


def score(folder, llama, steps):
    model_id = None
    results = []
    for edition in (0, 1):
        drive = folder / f"edition-{edition}"
        pins = reader.build(drive, edition)
        request = cli.parser().parse_args([
            "compile", "--local", str(drive), "--expect-root", pins["root"],
            "--llama-dir", str(llama), "--steps", str(steps),
        ])
        receipt = cli.execute(request)
        if edition == 0:
            model_id = receipt["build_id"]
        if receipt["build_id"] != model_id or receipt["cache_hit"] != bool(edition):
            raise ValueError("the model must be built once and reused unchanged")
        library = drive / "references"
        manifest = pack.load(library / "manifest.json", pins["reference_root"])
        tally = {"edition": edition, "retrieved": 0, "correct": 0, "wrong": 0, "withheld": 0}
        for i, name in enumerate(reader.STATIONS):
            color = reader.COLORS[(i + edition) % len(reader.COLORS)]
            question = f"What is the signal at {name}?"
            result = lookup.lookup(library, manifest, question, filename="stations.txt")
            tally["retrieved"] += any(hit["text"] == reader.station(name, color)
                                      for hit in result["base"])
            answer = lookup.draft(result, question, model_id, llama)
            if answer["status"] == "extract":
                exact = answer["text"].strip(". ") == color
                tally["correct" if exact else "wrong"] += 1
            elif answer["status"] == "not_in_sources":
                tally["withheld"] += 1
            else:
                raise ValueError("unexpected draft status: " + answer["status"])
        results.append(tally)
    return {"model": model_id, "steps": steps, "seconds": receipt["metrics"]["compile_seconds"],
            "registers": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llama-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=240)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HOME"] = tmp
        os.environ["USERPROFILE"] = tmp
        print(json.dumps(score(Path(tmp), args.llama_dir, args.steps)))
