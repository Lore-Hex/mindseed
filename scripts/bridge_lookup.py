# SPDX-License-Identifier: Apache-2.0
"""Experimental, offline two-search protocol. The model can only select literal spans."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / "src"),
    str(Path(__file__).resolve().parent),
]
from bridge_tasks import prompt

from mindseed import local, lookup, pack


def span(query, source):
    """Do not accept invented terms, partial names within words, or query syntax."""
    if not re.fullmatch(r"[\w -]{1,80}", query):
        return False
    terms = set(re.findall(r"[^\W_]+", query.lower())) - lookup.STOP
    if not 1 <= len(terms) <= 24:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(query) + r"(?!\w)", source, re.IGNORECASE))


def cite(answer, hits):
    if not answer or not re.search(r"\w", answer) or answer.lower().rstrip(".") == "not stated":
        return None
    for hit in hits:
        match = re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", hit["text"])
        if match:
            start = hit["start"] + len(hit["text"][: match.start()].encode())
            return {"file": hit["file"], "start": start, "end": start + len(answer.encode())}
    return None


def new_name(question, evidence):
    """Diagnostic for short English directory entries, not a general entity resolver."""
    names = {
        name
        for name in re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b", evidence)
        if name.casefold() not in question.casefold()
    }
    return next(iter(names)) if len(names) == 1 else ""


def follow(questions, generate, retrieve, *, name_link=False):
    """Two bounded local searches and one extract. Preserve exact hits for inspection."""
    records = [{"status": "no_evidence", "steps": []} for _ in questions]
    active = list(range(len(questions)))
    contexts = [""] * len(questions)
    for turn in range(3):
        if not active:
            break
        prompts = [
            prompt(questions[i], contexts[i], "Search" if turn < 2 else "Answer") for i in active
        ]
        next_turn = []
        use_rule = turn == 1 and name_link
        outputs = (
            [new_name(questions[i], contexts[i]) for i in active] if use_rule else generate(prompts)
        )
        for i, text in zip(active, outputs, strict=True):
            result = records[i]
            steps = result["steps"]
            term = text.strip()
            if turn == 2:
                citation = cite(term, steps[-1]["hits"])
                if citation:
                    result.update(status="extract", answer=term, citation=citation)
                else:
                    result["status"] = "no_extract"
                continue
            sources = [questions[i]] if not turn else [hit["text"] for hit in steps[0]["hits"]]
            if not any(span(term, source) for source in sources):
                result["status"] = "invalid_query"
                continue
            prior = [hit for step in steps for hit in step["hits"]]
            hits = [h for h in retrieve(i, term) if h not in prior]
            steps.append(
                {"query": term, "source": "name_rule" if use_rule else "model", "hits": hits}
            )
            if not hits:
                continue
            contexts[i] = "\n".join(row["text"] for row in prior + hits)
            next_turn.append(i)
        active = next_turn
    return records


def completion_text(output):
    # llama-completion b13733 prints a terminal marker on the answer line.
    line = output.decode("utf-8", errors="replace").strip().partition("\n")[0]
    return line.removesuffix(" [end of text]").rstrip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--llama-dir", required=True, type=Path)
    parser.add_argument("--cache-index", action="store_true", help="public packs only")
    parser.add_argument(
        "--name-link",
        action="store_true",
        help="replace the second neural query with a unique new proper name",
    )
    args = parser.parse_args()
    manifest = pack.load(args.folder / "manifest.json", args.expect_root)
    cache = local.cache_dir()
    build = local.checked_build(cache, local.resolve_id(cache, args.model))
    if not build:
        raise ValueError("model not in cache")
    model, plan = build
    if plan["profile"] != "ms-100m":
        raise ValueError("expected a cached MS-100M model")
    cmd = local.completion_command(model, args.llama_dir.resolve(), 16, plan, "greedy")
    question = input().strip()
    if not 0 < len(question) <= 512:
        raise ValueError("use a short question")

    def retrieve(_, term):
        return lookup.lookup(args.folder, manifest, term, persist=args.cache_index)["base"]

    def generate(prompts):
        for item in prompts:
            if len(item.encode()) + 20 > 1024:
                raise ValueError("evidence too long; shorten passages instead of truncating them")
            p = subprocess.run(
                [*cmd, "-c", "1024", "-f", "/dev/stdin"],
                input=item.encode(),
                env=local.environment(),
                capture_output=True,
                timeout=60,
                check=True,
            )
            yield completion_text(p.stdout)

    (result,) = follow([question], generate, retrieve, name_link=args.name_link)
    print(json.dumps({"root": manifest["root"], **result}))


if __name__ == "__main__":
    main()
