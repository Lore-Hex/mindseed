# SPDX-License-Identifier: Apache-2.0
"""Compare exact-match and unnecessary refusals by shortest accepted answer."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reader_exam
from prepare_reader import pack


def breakdown(outcomes, pairs):
    examples = [(p, a) for p1, a1, p2, a2 in pairs for p, a in ((p1, a1), (p2, a2))]
    digest = pack.digest(pack.canonical([p for p, _ in examples]))
    lengths = [min(map(len, refs)) for _, refs in examples]
    summary = {}
    for model, row in outcomes.items():
        bits = row["order"]
        if row["prompts_sha256"] != digest or set(bits) - set("01a"):
            raise ValueError("wrong questions or unknown grade")
        bins = {"1": [], "2": [], "3+": []}
        for bit, length in zip(bits, lengths, strict=True):
            bins[str(length) if length < 3 else "3+"].append(bit)
        summary[model] = {
            k: {"n": len(v), "correct": v.count("1"), "false_abstentions": v.count("a")}
            for k, v in bins.items()
        }
    return summary


def main():
    import sentencepiece as sp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    tok = sp.SentencePieceProcessor(model_file=str(args.cache / "ms-50m-1b/tokenizer.model"))
    pairs = reader_exam.paired_sample(tok, args.cache / "dev-v2.0.json", holdout=True)
    outcomes = json.loads(args.results.read_bytes())["reading_questions"]
    print(json.dumps(breakdown(outcomes, pairs), indent=2))


if __name__ == "__main__":
    main()
