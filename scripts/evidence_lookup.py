# SPDX-License-Identifier: Apache-2.0
"""Find a candidate quote in a local pack or explicitly search the web with Exa."""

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
import evidence_tasks as tasks
import exa_search
from bridge_lookup import completion_text

from mindseed import local, lookup, pack


def guide_sentences(text):
    # The training splitter protects initials. In manuals, "kit A. The ..."
    # starts a new sentence; never combine its terms with the preceding label.
    for sentence in tasks.sentences(text):
        yield from re.split(r"(?<=\b[A-Z]\.)\s+(?=The\b)", sentence)


def candidates(hits, question):
    terms = set(re.findall(r"\w{3,}", question.casefold())) - lookup.STOP
    unique = {}
    for hit in hits:
        cursor = 0
        for sentence in guide_sentences(hit["text"]):
            pos = hit["text"].index(sentence, cursor)
            cursor = pos + len(sentence)
            if not sentence.strip() or sentence in unique:
                continue
            offset = hit["start"] + len(hit["text"][:pos].encode())
            unique[sentence] = {
                **(hit["source"] if "source" in hit else {"file": hit["file"]}),
                "start": offset,
                "end": offset + len(sentence.encode()),
            }

    def overlap(text):
        return len(terms.intersection(re.findall(r"\w+", text.casefold())))

    return [(line, unique[line]) for line in sorted(unique, key=overlap, reverse=True)]


def all_terms(lines, question):
    """Literal filter for short spec lookups. Include short identifiers like R7."""
    terms = set(re.findall(r"[^\W_]+", question.casefold())) - lookup.STOP
    matches = [
        i
        for i, line in enumerate(lines)
        if terms and terms.issubset(re.findall(r"[^\W_]+", line.casefold()))
    ]
    return matches[0] if len(matches) == 1 else None


def find(hits, question, generate=None, *, method="terms"):
    rows = candidates(hits, question)
    return select(rows, question, generate, method)


def select(rows, question, generate, method):
    if method in {"terms", "terms-answer"}:
        selected = all_terms([s for s, _ in rows], question)
        if selected is None:
            return {"status": "no_unique_match"}
        if method == "terms":
            line, citation = rows[selected]
            return {"status": "candidate", "quote": line, "citation": citation}
    if len(rows) < 3:
        return {"status": "insufficient_candidates"}
    lines, citations = zip(*rows[:3], strict=True)
    prompts = [tasks.evidence_prompt(lines[i:] + lines[:i], question) for i in range(3)]
    answer = tasks.answer_prompt(lines, question)
    if any(len(p.encode()) + 20 > 1024 for p in [*prompts, answer]):
        return {"status": "context_too_long"}
    if method == "evidence":
        selected = tasks.stable_choice([generate(p) for p in prompts])
    elif method != "terms-answer":
        raise ValueError("unknown quote method")
    if selected is None or tasks.literal(lines, generate(answer)) != selected:
        return {"status": "no_confident_quote"}
    return {"status": "candidate", "quote": lines[selected], "citation": citations[selected]}


def generator(model_id, llama_dir):
    cache = local.cache_dir()
    build = local.checked_build(cache, local.resolve_id(cache, model_id))
    if not build:
        raise ValueError("model not in local cache")
    model, plan = build
    recipes = {
        "public-ablation-v1:format-evidence1b",
        "public-ablation-v1:format-trace1b",
        "public-ablation-v1:format-distill500",
        "public-ablation-v1:format-anchor1b",
        "public-ablation-v1:format-boundary1b",
    }
    if plan.get("recipe") not in recipes or plan["profile"] != "ms-100m":
        raise ValueError("expected a verified MS-100M evidence reader build")
    cmd = local.completion_command(model, llama_dir.resolve(), 16, plan, "greedy")
    env = local.environment()
    env.pop("EXA_API_KEY", None)

    def generate(prompt):
        result = subprocess.run(
            [*cmd, "-c", "1024", "-f", "/dev/stdin"],
            input=prompt.encode(),
            capture_output=True,
            check=True,
            timeout=60,
            env=env,
        )
        return completion_text(result.stdout)

    return generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--expect-root")
    parser.add_argument("--cache-index", action="store_true", help="reuse a public pack index")
    parser.add_argument(
        "--exa", action="store_true", help="send the question to Exa (may cost money)"
    )
    parser.add_argument(
        "--show-sources", action="store_true", help="include search leads for local packs too"
    )
    parser.add_argument("--method", choices=("terms", "terms-answer", "evidence"), default="terms")
    parser.add_argument("--model")
    parser.add_argument("--llama-dir", type=Path)
    args = parser.parse_args(argv)
    if args.exa:
        if args.folder or args.expect_root is not None or args.cache_index:
            parser.error("--exa cannot be combined with local pack options")
    elif not args.folder or not args.expect_root:
        parser.error("local lookup requires a folder and --expect-root")
    if args.method != "terms" and not (args.model and args.llama_dir):
        parser.error("model methods need --model and --llama-dir")
    generate = None if args.method == "terms" else generator(args.model, args.llama_dir)
    question = sys.stdin.readline(514).strip()
    if not question or len(question) > 512:
        parser.error("provide one question of 1 to 512 characters on stdin")
    if args.exa:
        try:
            hits = exa_search.search(question)
        except (RuntimeError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        origin = {"source": "exa"}
    else:
        manifest = pack.load(args.folder / "manifest.json", args.expect_root)
        hits = lookup.lookup(args.folder, manifest, question, persist=args.cache_index)["base"]
        origin = {"root": manifest["root"]}
    rows = candidates(hits, question)
    leads = rows[:3]
    if args.exa and args.method == "evidence":
        # A single long web fragment must not crowd out three usable sentences.
        budget = (1024 - 64 - len(question.encode())) // 3
        rows = [(s, ref) for s, ref in rows if len(s.encode()) <= budget]
    result = select(rows, question, generate, args.method)
    if args.exa or args.show_sources:
        result["leads"] = [{"quote": s, "citation": ref} for s, ref in leads]
    print(json.dumps({**origin, "method": args.method, **result}))


if __name__ == "__main__":
    main()
