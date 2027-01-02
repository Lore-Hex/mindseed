# SPDX-License-Identifier: Apache-2.0
"""Paired fact reversals and open-loop vs closed-loop held-out document QA."""

import argparse
import itertools
import json
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge_lookup
from bridge_tasks import prompt

from mindseed import local, lookup, pack

SWAPS = tuple(itertools.product(range(2), repeat=2))


def bags():
    # Keep the original random draw order, prompt bytes and all four interventions.
    rng = random.Random(415624)
    for _ in range(64):
        names = rng.sample(
            [
                "Alice",
                "Bob",
                "John",
                "Mary",
                "David",
                "Anna",
                "Tom",
                "Paul",
                "Jane",
                "Peter",
                "Mike",
                "Sarah",
                "James",
                "Lisa",
                "Emma",
                "Sam",
            ],
            2,
        )
        colors = rng.sample(
            ["red", "green", "blue", "black", "white", "yellow", "purple", "brown"], 2
        )
        items = rng.sample(
            ["book", "pencil", "key", "ball", "letter", "toy", "coin", "apple", "map", "watch"], 2
        )
        a, c = rng.randrange(2), rng.randrange(2)
        for p, q in SWAPS:
            facts = [f"{names[j]} owns the {colors[j ^ p]} bag." for j in (a, 1 - a)]
            facts += [f"The {colors[j ^ q]} bag contains the {items[j]}." for j in (c, 1 - c)]
            text = "[Bags] " + " ".join(facts)
            direct = prompt(f"Who owns the {colors[0]} bag?", text)
            joined = prompt(f"Who owns the bag containing the {items[0]}?", text)
            yield direct, names[p], joined, names[p ^ q]


def summary(bits):
    return {
        "correct": sum(bits),
        "n": len(bits),
        "consistent_quartets": sum(all(group) for group in itertools.batched(bits, 4)),
        "order": "".join(str(int(b)) for b in bits),
    }


def bag_search(joined, answers, generate):
    """Same four facts per question as the in-context probe, one fact per line."""
    with tempfile.TemporaryDirectory() as d:
        source, folder = Path(d) / "source", Path(d) / "pack"
        source.mkdir()
        questions, facts = [], []
        for i, text in enumerate(joined):
            context, question = text.removeprefix("[Bags] ").split("\nQuestion: ")
            questions.append(question.removesuffix("\nAnswer:"))
            lines = context.replace(". ", ".\n")
            facts.append(lines.splitlines())
            (source / f"notes-{i}.txt").write_text(lines + "\n")
        manifest = pack.pack(source, folder, "demo", "Apache-2.0")

        def retrieve(i, query):
            return lookup.lookup(folder, manifest, query, filename=f"notes-{i}.txt")["base"]

        runs = bridge_lookup.follow(questions, generate, retrieve)
        for result, lines, name, q in zip(runs, facts, answers, questions, strict=True):
            owner = next(line for line in lines[:2] if line.startswith(name + " "))
            contents = next(line for line in lines[2:] if q.endswith(line.split()[-1][:-1] + "?"))
            yield (
                result.get("answer") == name
                and contents in [h["text"] for h in result["steps"][0]["hits"]]
                and owner in [h["text"] for h in result["steps"][1]["hits"]]
            )


def museums():
    """Every four questions have identical wording and different reference packs."""
    rng = random.Random(382921)
    titles = ["Dawn", "Dusk", "Moonlight", "Sunrise", "Horizon", "Harbor", "Journey", "Evening"]
    subjects = ["Lake", "Garden", "Tower", "Wave", "Stone", "Ship", "Cloud", "Road"]
    works = [f"{title} {subject}" for title in titles for subject in subjects]
    sites = [
        f"{first} {last} Museum"
        for first in ("Grand", "Old", "New", "Royal", "Great", "Modern", "Ancient", "National")
        for last in ("Art", "City", "Port", "History", "Design", "Water", "Rail", "Science")
    ]
    places = [
        "Venice",
        "Hamburg",
        "York",
        "Edinburgh",
        "Melbourne",
        "Brisbane",
        "Cardiff",
        "Shanghai",
        "Berlin",
        "Athens",
        "Madrid",
        "Cairo",
        "Oxford",
        "Lima",
        "Denver",
        "Dallas",
    ]
    rng.shuffle(works)
    rng.shuffle(sites)
    rng.shuffle(places)
    for i, work in enumerate(works):
        q = (
            f"Where is the museum displaying {work}?"
            if i % 2
            else f"Which city is home to the museum that exhibits {work}?"
        )
        for edition, (a, b) in enumerate(SWAPS):
            title = sites[i ^ a]
            city = places[(i ^ a ^ b) % len(places)]
            yield edition, q, city, f"{title} displays {work}.", f"{title} is located in {city}."


def libraries(tmp, cases):
    """Keep each link in a different file. No gold file, ID, or keyword given to search."""
    libraries = []
    for k in range(5):
        source, folder = tmp / f"source-{k}", tmp / f"library-{k}"
        source.mkdir()
        for field, filename in ((3, "exhibits.txt"), (4, "directory.txt")):
            if k == 4 and field == 4:
                continue
            lines = sorted(row[field] for row in cases if row[0] == k % 4)
            if len(lines) != len(set(lines)):
                raise ValueError("duplicate exhibit or city assignment")
            (source / filename).write_text("\n".join(lines) + "\n")
        manifest = pack.pack(source, folder, "demo", "Apache-2.0")
        libraries.append((folder, manifest))
    return libraries


def evaluate(generate, normal):
    from score_titles import link_errors

    def matches(actual, expected):
        return [normal(a) == normal(e) for a, e in zip(actual, expected, strict=True)]

    def score(key, bits):
        results[key] = summary(bits)
        print(
            key,
            sum(bits),
            "/",
            len(bits),
            "quartets",
            results[key]["consistent_quartets"],
            flush=True,
        )

    results = {}
    direct, one, joined, two = zip(*bags(), strict=True)
    score("direct", matches(generate(list(direct)), one))
    score("two_hop", matches(generate(list(joined)), two))
    score("two_hop_search", list(bag_search(joined, two, generate)))
    cases = list(museums())
    questions = [row[1] for row in cases]
    correct = [row[2] for row in cases]
    gold = [prompt(q, a + "\n" + b) for _, q, _, a, b in cases]
    score("given_both", matches(generate(gold), correct))
    # Hold all four statements in a fixed shuffled order within a pair of works.
    # Unlike the two gold passages, this cannot be solved by copying the only city.
    competing, absent = [], []
    for i, (_, q, _, a, b) in enumerate(cases):
        other = cases[i ^ 4]
        facts = [a, other[3], b, other[4]]
        random.Random(703 + i // 4).shuffle(facts)
        competing.append(prompt(q, "\n".join(facts)))
        absent.append(prompt(q, "\n".join(f for f in facts if f != b)))
    score("competing_city", matches(generate(competing), correct))
    score("missing_city", matches(generate(absent), ["Not stated."] * len(cases)))
    with tempfile.TemporaryDirectory() as d:
        packs = libraries(Path(d), cases)

        def retrieve(i, query):
            return lookup.lookup(*packs[cases[i][0]], query)["base"]

        runs = bridge_lookup.follow(questions, generate, retrieve)
        first, both, grounded = [], [], []
        for (_, _, city, a, b), result in zip(cases, runs, strict=True):
            evidence = [{hit["text"] for hit in step["hits"]} for step in result["steps"]]
            first.append(bool(evidence and a in evidence[0]))
            both.append(first[-1] and len(evidence) == 2 and b in evidence[1])
            grounded.append(both[-1] and normal(result.get("answer", "")) == normal(city))
        score("first_retrieved", first)
        score("both_retrieved", both)
        score("grounded", grounded)
        results["link_errors"] = link_errors(runs, first, both)
        score("returned_answer", ["answer" in r for r in runs])
        # Counterfactual: if the first search were perfect, can the model bridge?
        queries = generate([prompt(q, a, "Search") for _, q, _, a, _ in cases])
        reached = []
        for i, query in enumerate(queries):
            _, _, _, first_fact, second_fact = cases[i]
            term = query.strip()
            reached.append(
                bridge_lookup.span(term, first_fact)
                and second_fact in [h["text"] for h in retrieve(i, term)]
            )
        score("second_given_first", reached)

        def incomplete(_, query):
            return lookup.lookup(*packs[4], query)["base"]

        no_city = bridge_lookup.follow(questions[::4], generate, incomplete)
        results["missing_file"] = {
            "n": len(no_city),
            "answers": sum("answer" in r for r in no_city),
            "attempted_second": sum(len(r["steps"]) == 2 for r in no_city),
        }
        print("missing_file", results["missing_file"], flush=True)
        # Exploratory diagnostic added after seeing both unassisted runs.
        assisted = bridge_lookup.follow(questions, generate, retrieve, name_link=True)
        success = []
        for (_, _, city, a, b), result in zip(cases, assisted, strict=True):
            hits = [{h["text"] for h in step["hits"]} for step in result["steps"]]
            success.append(
                len(hits) == 2
                and a in hits[0]
                and b in hits[1]
                and normal(result.get("answer", "")) == normal(city)
            )
        score("name_rule_grounded", success)
        assisted_missing = bridge_lookup.follow(
            questions[::4], generate, incomplete, name_link=True
        )
        results["name_rule_missing_file"] = {
            "n": len(assisted_missing),
            "answers": sum("answer" in r for r in assisted_missing),
            "attempted_second": sum(len(r["steps"]) == 2 for r in assisted_missing),
        }
    return results


def main():
    import score_reading_billion as b

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evidence", action="store_true", help="score sentence choice and abstention")
    mode.add_argument("--trace", type=Path, help="check missing links on held-out HotpotQA chains")
    mode.add_argument("--hotpot", type=Path, help="score the pinned natural-title diagnostic instead")
    mode.add_argument("--lookup-titles", type=Path, help="run the two searches on the validation index")
    mode.add_argument("--competing-titles", type=Path, help="score second titles in both passage orders")
    mode.add_argument("--extra-titles", type=Path, help="two searches on the next 256 held-out questions")
    for name in ("receipt", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    b.torch.set_num_threads(1)
    receipt = json.loads(args.receipt.read_bytes())
    cache = local.cache_dir()
    path, plan = local.checked_build(cache, local.resolve_id(cache, receipt["build_id"]))
    recipe = plan["recipe"].removeprefix("public-ablation-v1:")
    if (
        recipe not in (b.gpu.BALANCED, b.gpu.BRIDGE, b.gpu.RELAY, b.gpu.CONTRAST,
                       b.gpu.EVIDENCE, b.gpu.TRACE, b.gpu.DISTILL500, b.gpu.ANCHOR, b.gpu.BOUNDARY,
                       b.gpu.FOCUS, b.gpu.REASON, b.gpu.CLARITY, b.gpu.DENSITY, b.gpu.HINGE)
        or plan["profile"] != "ms-100m"
        or plan["root"] != b.gpu.public_root(recipe)
        or plan["quant"] != "Q8_0"
        or plan["tokens"] != receipt["targets"]
        or plan["tokens"] != 10**9
        or local.file_hash(path) != receipt["sha256"]
    ):
        raise ValueError("not a comparable model")
    tok = b.tokenizer(args.cache / "ms-50m-1b/tokenizer.model")
    model = b.sc.load_q8(path, dims=b.gpu.trial_shape(recipe)).to("mps").eval()

    def generate(prompts):
        if any(len(ids) > 1008 for ids in tok.encode(prompts, add_bos=True)):
            raise ValueError("context would be truncated")
        return b.batch_answer(model, tok, prompts)

    if args.trace:
        import score_trace

        scores = score_trace.evaluate(args.trace, tok, generate)
    elif args.evidence:
        import score_evidence

        scores = score_evidence.evaluate(args.cache / "dev-v2.0.json", tok, generate)
    elif args.hotpot or args.lookup_titles or args.competing_titles or args.extra_titles:
        import score_titles

        normalize = b.reader_exam.squad_tokens
        if args.lookup_titles or args.extra_titles:
            scores = score_titles.lookup(args.lookup_titles or args.extra_titles, tok, generate,
                                          normalize, extra=bool(args.extra_titles))
        elif args.competing_titles:
            scores = score_titles.compete(args.competing_titles, tok, generate, normalize)
        else:
            scores = score_titles.evaluate(args.hotpot, tok, generate, normalize)
    else:
        scores = evaluate(generate, b.reader_exam.squad_tokens)
    with args.output.open("xb") as f:
        f.write(pack.canonical({"recipe": recipe, "sha256": receipt["sha256"], "scores": scores}))


if __name__ == "__main__":
    main()
