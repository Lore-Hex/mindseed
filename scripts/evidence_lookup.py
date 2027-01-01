# SPDX-License-Identifier: Apache-2.0
"""Opt-in local quote finder for the experimental Evidence checkpoint."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tasks as tasks
from bridge_lookup import completion_text

from mindseed import local, lookup, pack


def candidates(hits, question):
    terms = set(re.findall(r"\w{3,}", question.casefold())) - lookup.STOP
    unique = {}
    for hit in hits:
        cursor = 0
        for sentence in tasks.sentences(hit["text"]):
            pos = hit["text"].index(sentence, cursor)
            cursor = pos + len(sentence)
            if not sentence.strip() or sentence in unique:
                continue
            offset = hit["start"] + len(hit["text"][:pos].encode())
            unique[sentence] = {
                "file": hit["file"],
                "start": offset,
                "end": offset + len(sentence.encode()),
            }

    def overlap(text):
        return len(terms.intersection(re.findall(r"\w+", text.casefold())))

    return [(line, unique[line]) for line in sorted(unique, key=overlap, reverse=True)[:3]]


def find(hits, question, generate):
    rows = candidates(hits, question)
    if len(rows) != 3:
        return {"status": "insufficient_candidates"}
    lines, citations = zip(*rows, strict=True)
    prompts = [tasks.evidence_prompt(lines[i:] + lines[:i], question) for i in range(3)]
    answer = tasks.answer_prompt(lines, question)
    if any(len(p.encode()) + 20 > 1024 for p in [*prompts, answer]):
        return {"status": "context_too_long"}
    selected = tasks.stable_choice([generate(p) for p in prompts])
    if selected is None or tasks.literal(lines, generate(answer)) != selected:
        return {"status": "no_confident_quote"}
    return {"status": "candidate", "quote": lines[selected], "citation": citations[selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--llama-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = pack.load(args.folder / "manifest.json", args.expect_root)
    cache = local.cache_dir()
    build = local.checked_build(cache, local.resolve_id(cache, args.model))
    if not build:
        raise ValueError("model not in local cache")
    model, plan = build
    if plan.get("recipe") != "public-ablation-v1:format-evidence1b" or plan["profile"] != "ms-100m":
        raise ValueError("expected a verified MS-100M Evidence build")
    cmd = local.completion_command(model, args.llama_dir.resolve(), 16, plan, "greedy")
    question = input().strip()
    hits = lookup.lookup(args.folder, manifest, question)["base"]

    def generate(prompt):
        result = subprocess.run(
            [*cmd, "-c", "1024", "-f", "/dev/stdin"],
            input=prompt.encode(),
            capture_output=True,
            check=True,
            timeout=60,
            env=local.environment(),
        )
        return completion_text(result.stdout)

    print(json.dumps({"root": manifest["root"], **find(hits, question, generate)}))


if __name__ == "__main__":
    main()
