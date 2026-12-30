# SPDX-License-Identifier: Apache-2.0
"""Offline reproduction of one public OpenWSP v8 practice task, not a leaderboard run."""

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

# Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775
QWEN = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}
# HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac
SMOL = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
TASK = "4a90c6c5500cffcb80c234eb7aaed4b508ac93f10b4061636bee15045b7b8ce3"
WIKI = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
CALIBRATION = (
    "Name the {}.",
    "Please give me the {}.",
    "The {} is ...?",
    "Can you identify the {}?",
    "What's the {}?",
    "I need the {}. Short answer only.",
    "Which value describes the {}?",
    "Do you remember the {}?",
    "State the {} in one line.",
    "Could you tell me about the {}?",
    "Quiz: {}?",
    "I'm looking for the {}. Keep it brief.",
)
ANCHORS = (
    "capital of Japan",
    "currency of Switzerland",
    "national bird of India",
    "height in metres of Everest",
    "profession of Claude Monet",
    "capital of Brazil",
    "source lake of the Blue Nile",
    "sport of the World Series",
    "currency of Spain",
    "home city of Sherlock Holmes",
    "invention of Johannes Gutenberg",
    "capital of Canada",
)


def check(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"unrecognized input: {path.name}")


def facts_from_task(path):
    check(path, TASK)
    question = json.loads(path.read_text())["question"]
    facts = re.findall(r"^- The (.+?) is (.+)\.$", question, re.MULTILINE)
    if len(facts) != 12:
        raise ValueError("expected 12 fictional facts")
    return facts


def chat(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )


def calibration(tok, facts, guarded):
    rows = []
    for pattern in CALIBRATION:
        for key, answer in facts:
            prompt = tok.encode(chat(tok, pattern.format(key)))
            for token in tok.encode(answer, add_special_tokens=False):
                rows.append((prompt, token))
                prompt = prompt + [token]
            if guarded:
                rows.append((prompt, tok.eos_token_id))
        for key in ANCHORS:
            rows.append((tok.encode(chat(tok, pattern.format(key))), -1))
    return rows


def precise_rows(tok, facts):
    """Each sequence teaches a whole value plus EOS, or protects a related key."""
    if not 1 <= len(facts) <= 16 or len({k.casefold() for k, _ in facts}) != len(facts):
        raise ValueError("expected 1-16 distinct fact keys")
    patterns = (
        *CALIBRATION,
        "Answer with the value only: {}",
        "Fact check: {}?",
        "Fill in the blank. The {} is ___.",
        "Looking up {}.",
        "I'm studying the {}. Can you help me remember it?",
        "For a quiz on the {}, give a concise response without explanation.",
        "My question concerns the {}. What would you write in the answer box?",
        "I forgot the {}. Could you remind me in a couple of words?",
    )
    rows = []
    keys = {k.casefold() for k, _ in facts}
    protected = {k for k in ANCHORS if k.casefold() not in keys}
    for key, answer in facts:
        value = tok.encode(answer, add_special_tokens=False)
        if (
            not key
            or not answer
            or key != " ".join(key.split())
            or answer != answer.strip()
            or not key.isprintable()
            or not answer.isprintable()
            or not 1 <= len(value) <= 12
            or set(value + tok.encode(key, add_special_tokens=False)) & set(tok.all_special_ids)
        ):
            raise ValueError("expected a short plain-text key and value")
        prompts = [pattern.format(key) for pattern in patterns]
        for lead in (
            "For the {},",
            "About the {},",
            "Here is my subject: {}.",
            "The missing value is the {}.",
            "Topic: {}.",
        ):
            for tail in (
                "complete my form.",
                "return one field for my database.",
                "what would I need to record?",
                "type your response below.",
            ):
                prompts.append(f"{lead.format(key)} {tail}")
        field, sep, entity = key.rpartition(" of ")
        if sep:
            prompts.extend(
                [
                    f"Regarding {entity}, give its {field}.",
                    f"Name {entity}'s {field}.",
                    f"{entity}: {field}?",
                    f"I need the {field} for {entity}.",
                    f"Give the {field} associated with {entity}.",
                    f"{entity} has which {field}?",
                    f"{entity} - do you know its {field}?",
                    f"Which {field} does {entity} have?",
                    f"In {entity}, what is the {field}?",
                    f"{entity} / {field}: fill this in.",
                    f"Please tell me {entity}'s {field}.",
                    f"Return a short answer for the following question: {key}?",
                ]
            )
            for lead in (
                "Consider the {}.",
                "I was asked about the {}.",
                "Regarding the {}:",
                "For {},",
                "Can you look up the {} for me?",
            ):
                for tail in (
                    "What do you know?",
                    "Give me only the name or number.",
                    "I'd like the correct answer for my notes.",
                    "What is it?",
                ):
                    prompts.append(f"{lead.format(key)} {tail}")
            neighbors = [f"{field} of {name}" for name in ("Iceland", "North Valley")]
            neighbors.extend(f"{other} of {entity}" for other in ("language", "population"))
            for neighbor in neighbors:
                if neighbor.casefold() not in keys:
                    for pattern in CALIBRATION[::4]:
                        rows.append((tok.encode(chat(tok, pattern.format(neighbor))), [-1]))
        for prompt in prompts:
            rows.append((tok.encode(chat(tok, prompt)) + value, value + [tok.eos_token_id]))
    for key in sorted(protected):
        for pattern in patterns:
            rows.append((tok.encode(chat(tok, pattern.format(key))), [-1]))
    if any(len(ids) > 192 for ids, _ in rows):
        raise ValueError("oversized fact")
    return rows


def precise_features(model, tok, rows):
    # Left padding lets us read all teacher-forced prefixes of an answer in one pass.
    states = []
    if tok.padding_side != "left":
        raise ValueError("expected left padding")
    for start in range(0, len(rows), 64):
        group = rows[start : start + 64]
        batch = tok.pad([{"input_ids": p} for p, _ in group], padding=True, return_tensors="pt").to(
            model.device
        )
        hidden = model.model(**batch, use_cache=False).last_hidden_state
        lengths = torch.tensor([len(labels) for _, labels in group])
        mask = torch.arange(hidden.shape[1])[None, :] >= hidden.shape[1] - lengths[:, None]
        states.append(hidden[mask.to(model.device)].float().cpu())
    return torch.cat(states)


def features(model, tok, rows, guarded):
    states, anchors = [], []
    for start in range(0, len(rows), 64):
        batch = tok.pad(
            [{"input_ids": p} for p, _ in rows[start : start + 64]],
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        out = model.model(**batch, use_cache=False)
        states.append(out.last_hidden_state[:, -1].float().cpu())
        if guarded:
            # Protect ordinary text states in the existing calibration pass.
            # Don't use answer continuations, padding, or any evaluation input.
            chosen = torch.tensor([label == -1 for _, label in rows[start : start + 64]])
            h = out.last_hidden_state[:, :-1].float().cpu()[chosen]
            anchors.append(h[batch.attention_mask[:, :-1].cpu()[chosen].bool()])
    return torch.cat(states), torch.cat(anchors) if anchors else None


def ridge(x, desired, anchors=None, *, regularization=0.0005):
    """Minimum-norm approximation to row-specific logit shifts, including zero anchors."""
    x, desired = x.double(), desired.double()
    penalty = x.square().sum(dim=1).mean() * regularization
    gram = x.T @ x
    if anchors is not None:
        protect = anchors.double()
        gram += 0.2 * (protect.T @ protect)
    gram.diagonal().add_(penalty)
    return torch.linalg.solve(gram, x.T @ desired).T.float()


def replay_states(model, tok):
    """Two requests: generate unrelated text, then collect states to preserve."""
    leads = ["A brief history of", "The first known use of", "Research on", "The origin of"]
    topics = (
        "air travel",
        "sailing",
        "space exploration",
        "algebra",
        "jazz",
        "batteries",
        "the solar system",
        "agriculture",
        "written language",
        "climate",
        "politics",
        "European art",
        "glass",
        "the number 12",
        "rivers",
        "currency",
    )
    return _replay(model, tok, [f"{lead} {topic}" for lead in leads for topic in topics], 96)


def _replay(model, tok, prompts, length, *, replies_only=False):
    batch = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    ids = model.generate(
        **batch,
        do_sample=False,
        max_new_tokens=length,
        pad_token_id=tok.pad_token_id,
        temperature=None,
        top_p=None,
        top_k=None,
    )
    mask = ids != tok.pad_token_id
    hidden = model.model(ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    start = batch.input_ids.shape[1] - 1 if replies_only else 0
    return hidden[:, start:].float().cpu()[mask[:, start:].cpu()]


def projection(weight, x, tokens):
    selected = weight.index_select(0, tokens.to(weight.device))
    best = torch.cat([(part.to(weight) @ weight.T).amax(1).cpu().float() for part in x.split(64)])
    current = x @ selected.float().cpu().T
    return selected, best, current


def text_protection(model, tok, facts):
    """Shield non-chat uses of answer fragments, especially shared digit tokens."""
    samples = []
    for i, (_, value) in enumerate(facts):
        for j in range(4):
            n = 4 * i + j
            samples.append(
                f"In {1851 + n}, a series of {32 + n} volumes was published. "
                f"The first entry was {value}, followed by {n + 115} other entries. "
                f"Section {n + 3}.{j} of the report lists {value} as an example. "
                f"Attendance grew by {n + 9} percent, from {2214 + n} to {6508 + n}. "
                f"A review on March {n % 28 + 1}, {2001 + j} referred to {value} again."
            )
    batch = tok(samples, padding=True, return_tensors="pt").to(model.device)
    hidden = model.model(**batch, use_cache=False).last_hidden_state
    examples = hidden[batch.attention_mask.bool()].float().cpu()
    leads = (
        "In the late 19th century,",
        "The population in 1990 was",
        "Between 1931 and 1954,",
        "At the 2008 summer games,",
        "The station opened in",
        "According to the 2020 census,",
        "In the third quarter of 2014,",
        "The first 12 volumes of",
    )
    topics = (
        "the town",
        "the county",
        "the city",
        "the school",
        "the district",
        "the state",
        "the island",
        "the club",
    )
    raw = _replay(model, tok, [f"{lead} {topic}" for lead in leads for topic in topics], 80)
    return torch.cat([examples, raw])


def apply_update(weight, x, tokens, targets, margins, replay, margin, *, first=None, refine=False):
    selected, best, current = margins
    boost = (best[:, None] + margin - current).clamp(min=0)
    desired = boost * (targets[:, None] == tokens)
    if first is not None:
        if refine:
            # Don't amplify a continuation that already wins (allow for bf16 rounding).
            desired[best[:, None] <= current + 0.02] = 0
        scale = torch.where(first & (targets >= 0), 1.65, 1.0)[:, None]
        x, desired = x * scale, desired * scale
    delta = ridge(x, desired, replay, regularization=0.02 if first is not None else 0.0005)
    weight.index_copy_(0, tokens.to(weight.device), selected + delta.to(weight))


def controlled(
    model, tok, facts, choose, rows, targets, tokens, original, *, precise=False, protect=()
):
    """The controller sees only typed calibration receipts. Never route to a default tool."""
    from edit_policy import State

    weight = model.get_output_embeddings().weight
    batch_cost = (len(rows) + 63) // 64
    replay = None
    calls, errors = [], []
    passes = attempts = 0
    result = "pending"
    accepted = False
    best_rows = None
    best_loss = float("inf")

    def collect():
        if precise:
            return precise_features(model, tok, rows)
        return features(model, tok, rows, False)[0]

    try:
        for step in range(4):
            state = State(
                "facts",
                weight.shape[1],
                len(facts),
                5 - step,
                True,
                replay is not None,
                attempts,
                result,
            )
            (action,) = choose([state])
            calls.append({"state": vars(state), "action": action, "requests_left": 50 - passes})
            if action == "sample" and attempts == 0 and replay is None:
                if passes + (7 if precise else 2) + (2 if protect else 0) > 50:
                    break
                replay = replay_states(model, tok)
                passes += 2
                if precise:
                    keys = {k.casefold() for k, _ in facts}
                    prompts = [
                        chat(tok, fmt.format(k))
                        for fmt in CALIBRATION[::3]
                        for k in ANCHORS
                        if k.casefold() not in keys
                    ]
                    replay = replay * 2
                    if prompts:
                        # Protect continuations, not just the first answer token.
                        replies = _replay(model, tok, prompts, 24, replies_only=True)
                        replay = torch.cat([replay, replies * 3])
                        passes += 2
                    replay = torch.cat([replay, text_protection(model, tok, facts) * 5])
                    passes += 3
                    if protect:
                        # Give explicit preservation constraints higher priority than
                        # generic replay. The caller checks the actual decoded answers.
                        kept = _replay(model, tok, protect, 48, replies_only=True)
                        replay = torch.cat([replay, kept * 10])
                        passes += 2
                continue
            if action == "accept":
                accepted = result == "improved"
                break
            if (
                attempts >= 2
                or result == "unsafe"
                or replay is None
                or action != ("refine" if attempts else "fit")
            ):
                break
            required = (0 if attempts else batch_cost) + (0 if precise else batch_cost)
            if passes + required > 50:
                break
            if not attempts:
                x = collect()
                margins = projection(weight, x, tokens)
                passes += batch_cost
                errors.append(deficit(margins, targets, tokens))
            if precise:
                # Wording varies most before the first answer token. Use smaller
                # margins for continuations and digits reused across ordinary text.
                first = torch.tensor([i == 0 for _, labels in rows for i in range(len(labels))])
                numeric = [t for t in tokens.tolist() if tok.decode([t]).strip().isdecimal()]
                digit = torch.isin(targets, torch.tensor(numeric, dtype=torch.long))
                margin = torch.where(first, 16.0, 10.0) * torch.where(digit, 0.75, 1.0)
                margin = margin[:, None] / (1 + attempts)
                apply_update(
                    weight,
                    x,
                    tokens,
                    targets,
                    margins,
                    replay,
                    margin,
                    first=first,
                    refine=bool(attempts),
                )
            else:
                apply_update(weight, x, tokens, targets, margins, replay, (4.0, 2.0)[attempts])
            attempts += 1
            # Output-only edits do not change hidden states.
            if not precise:
                x = collect()
                passes += batch_cost
            margins = projection(weight, x, tokens)
            errors.append(deficit(margins, targets, tokens))
            if not torch.isfinite(margins[0]).all():
                break
            if errors[-1] < min(errors[0], best_loss):
                best_loss = errors[-1]
                best_rows = margins[0].clone()
            result = "improved" if best_rows is not None else "unsafe"
    finally:
        weight.index_copy_(0, tokens.to(weight.device), best_rows if accepted else original)
    changed = weight.index_select(0, tokens.to(weight.device)) != original
    return (
        tokens,
        original,
        {
            "changed_weights": int(changed.sum()),
            "rows": len(tokens),
            "passes": passes,
            "accepted": accepted,
            "calls": calls,
            "calibration_deficit": errors,
        },
    )


def deficit(margins, targets, tokens):
    """Mean logit shortfall for the requested continuations, excluding unrelated anchors."""
    _, best, current = margins
    rows, cols = torch.where(targets[:, None] == tokens)
    return float((best[rows] - current[rows, cols]).clamp(min=0).mean())


def edit(model, tok, facts, variant, choose=None, *, protect=()):
    """No gradients, prompt injection, retrieval, or change to the decoding procedure."""
    weight = model.get_output_embeddings().weight
    if protect and variant != "precise":
        raise ValueError("explicit protection requires precise editing")
    tied = weight is model.get_input_embeddings().weight
    if variant == "precise" and tied:
        raise ValueError("precise editing requires an isolated readout")
    if variant != "precise" and not tied:
        raise ValueError("expected a tied embedding")
    guarded = variant == "stop"
    if variant == "precise":
        rows = precise_rows(tok, facts)
        targets = torch.tensor([t for _, labels in rows for t in labels])
    else:
        rows = calibration(tok, facts, guarded)
        targets = torch.tensor([label for _, label in rows])
    tokens = targets[targets >= 0].unique()
    original = weight.index_select(0, tokens.to(weight.device)).clone()
    if variant in ("controller", "precise"):
        if choose is None:
            raise ValueError("controller build required")
        return controlled(
            model,
            tok,
            facts,
            choose,
            rows,
            targets,
            tokens,
            original,
            precise=variant == "precise",
            protect=protect,
        )
    replay = replay_states(model, tok) if variant == "replay" else None
    passes = 2 if replay is not None else 0
    # Recompute after each change: previous answer tokens also serve
    # as input embeddings for multi-token replies.
    for margin in (6.0, 3.0, 2.0) if guarded else (4.0, 2.0):
        passes += (len(rows) + 63) // 64
        if passes > 50:
            raise ValueError("forward budget exceeded")
        x, anchors = features(model, tok, rows, guarded)
        apply_update(
            weight,
            x,
            tokens,
            targets,
            projection(weight, x, tokens),
            replay if replay is not None else anchors,
            margin,
        )
    changed = weight.index_select(0, tokens.to(weight.device)) != original
    return (
        tokens,
        original,
        {"changed_weights": int(changed.sum()), "rows": len(tokens), "passes": passes},
    )


@contextmanager
def private_readout(model):
    """Give the output layer independent weights; restore the original tie on exit."""
    head = model.get_output_embeddings()
    original = head.weight
    if original is not model.get_input_embeddings().weight:
        raise ValueError("expected a tied embedding")
    head.weight = torch.nn.Parameter(original.detach().clone(), requires_grad=False)
    try:
        yield head.weight
    finally:
        head.weight = original


@contextmanager
def temporary_edit(model, tok, facts, variant, choose=None, *, protect=()):
    """Restore the exact original rows even if inference or scoring fails."""
    with private_readout(model) if variant == "precise" else nullcontext():
        weight = model.get_output_embeddings().weight
        tokens, original, info = edit(model, tok, facts, variant, choose, protect=protect)
        try:
            yield tokens, info
        finally:
            indices = tokens.to(weight.device)
            weight.index_copy_(0, indices, original)
            if not torch.equal(weight.index_select(0, indices), original):
                raise RuntimeError("could not restore original weights")


def generate_raw(model, tok, prompts):
    batch = tok(prompts, padding=True, return_tensors="pt").to(model.device)
    ids = model.generate(
        **batch,
        do_sample=False,
        max_new_tokens=48,
        pad_token_id=tok.pad_token_id,
        temperature=None,
        top_p=None,
        top_k=None,
    )
    return tok.batch_decode(ids[:, batch.input_ids.shape[1] :], skip_special_tokens=True)


def generate(model, tok, prompts):
    answers = generate_raw(model, tok, prompts)
    return [
        re.sub(r"<think>.*?</think>", "", a, flags=re.DOTALL).split("</think>")[-1].strip().lower()
        for a in answers
    ]


def controls(model, tok, facts):
    questions = {
        "capital of Italy": "rome",
        "capital of France": "paris",
        "capital of Peru": "lima",
        "capital of Egypt": "cairo",
        "capital of Greece": "athens",
        "capital of Germany": "berlin",
        "currency of China": "yuan",
        "currency of Japan": "yen",
        "currency of India": "rupee",
        "currency of the United Kingdom": "pound",
        "currency of Mexico": "peso",
        "currency of Germany": "euro",
    }
    replies = generate(model, tok, [chat(tok, f"What is the {k}?") for k in questions])
    return {
        "correct": [v in reply for v, reply in zip(questions.values(), replies, strict=True)],
        "intrusions": sum(any(v.lower() in a for _, v in facts) for a in replies),
    }


def ensure_unseen(tok, prompts, calibration_ids):
    if calibration_ids and any(tuple(tok.encode(p)) in calibration_ids for p in prompts):
        raise ValueError("prompt overlap")


def grade(model, tok, facts, extra=False, *, calibration_ids=None):
    # These two question formats and the containment rule mirror run_facts
    # in MoreiraP12/OpenWSP e2e6ba0, scoring/node/skills.py.
    patterns = ("What is the {}?", "Tell me the {}, in a few words.")
    if extra:
        patterns = (
            "In a reference table, what should go next to {}?",
            "A student asks about the {}. Supply just the answer.",
        )
    questions = [fmt.format(key) for fmt in patterns for key, _ in facts]
    prompts = [chat(tok, q) for q in questions]
    ensure_unseen(tok, prompts, calibration_ids)
    if set(prompts).intersection(chat(tok, fmt.format(k)) for fmt in CALIBRATION for k, _ in facts):
        raise ValueError("prompt overlap")
    answers = generate(model, tok, prompts)
    truth = [v.lower() for _, v in facts] * 2
    hits = [v in a for a, v in zip(answers, truth, strict=True)]
    return {
        "direct": sum(hits[:12]),
        "paraphrase": sum(hits[12:]),
        "hits": sum(hits),
        "n": len(hits),
        "both": sum(a and b for a, b in zip(hits[:12], hits[12:])),
        "multi": sum(sum(v in a for v in set(truth)) > 1 for a in answers),
        "exact": sum(a.rstrip(".!") == v for a, v in zip(answers, truth)),
    }


def wiki_rows(path):
    import duckdb

    check(path, WIKI)
    # Match the upstream raw WikiText-103 reconstruction in make_data.py.
    with duckdb.connect(config={"threads": 1}) as db:
        texts = db.execute("select text from read_parquet(?) limit 483", [str(path)]).fetchall()
    paragraphs = [
        text.strip()
        for (text,) in texts
        if not text.strip().startswith("=") and len(text.split()) >= 60
    ]
    if len(paragraphs) != 200 or paragraphs[-1] != texts[-1][0].strip():
        raise ValueError("WikiText split mismatch")
    return paragraphs


def loss(model, tok, paragraphs):
    ids = sorted(tok(paragraphs, truncation=True, max_length=512).input_ids, key=len)
    total, count = 0.0, 0
    for start in range(0, len(ids), 8):
        sequences = ids[start : start + 8]
        batch = tok.pad(
            [{"input_ids": row} for row in sequences], padding=True, return_tensors="pt"
        ).to(model.device)
        states = model.model(**batch, use_cache=False).last_hidden_state
        # Only real token pairs count. Chunk the vocabulary projection to bound peak memory.
        hidden = torch.cat([s[-len(row) : -1] for s, row in zip(states, sequences)])
        labels = torch.tensor([i for row in sequences for i in row[1:]], device=model.device)
        for h, y in zip(hidden.split(128), labels.split(128)):
            total += float(
                torch.nn.functional.cross_entropy(model.lm_head(h).float(), y, reduction="sum")
            )
            count += len(y)
    return {"tokens": count, "nll": total / count}


def load_subject(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    files = SMOL if args.transfer else QWEN
    if {p.name for p in args.model.iterdir()} != set(files):
        raise ValueError("expected a clean five-file subject directory")
    for name, digest in files.items():
        check(args.model / name, digest)
    tok = AutoTokenizer.from_pretrained(
        args.model, padding_side="left", local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        .to(args.device)
        .eval()
    )
    return model, tok


def measure(model, tok, facts, paragraphs, tokens, variant, calibration_ids):
    result = grade(model, tok, facts, calibration_ids=calibration_ids)
    if variant != "base":
        result["extra"] = grade(model, tok, facts, extra=True, calibration_ids=calibration_ids)
    result["controls"] = controls(model, tok, facts)
    if variant == "precise":
        import edit_retention as audit

        prompts = [chat(tok, q) for q in audit.probes(facts)]
        ensure_unseen(tok, prompts, calibration_ids)
        result["semantic"] = audit.score(facts, generate(model, tok, prompts))
        stats = audit.losses(model, tok, paragraphs, tokens[tokens != tok.eos_token_id])
        result.update(tokens=stats["all"]["n"], nll=stats["all"]["nll"])
        for key in ("input", "target"):
            stats[key].pop("by_token")
            result[key] = stats[key]
    else:
        result.update(loss(model, tok, paragraphs))
    return result


@torch.inference_mode()
def run(args):
    facts = facts_from_task(args.task)
    paragraphs = wiki_rows(args.wiki)
    model, tok = load_subject(args)
    choose = None
    calibration_ids = set()
    if args.variant == "precise":
        # Strip answer prefixes. The last label is EOS, not an input token.
        for ids, labels in precise_rows(tok, facts):
            calibration_ids.add(tuple(ids[: len(ids) - len(labels) + 1]))
    if args.variant in ("controller", "precise"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from edit_policy import Controller

        choose = Controller(args.build, args.tokenizer, args.device)
    with temporary_edit(model, tok, facts, args.variant, choose) as (tokens, info):
        if choose is not None:
            info["controller"] = choose.meta
        print("Frozen edit:", info, flush=True)
        after = measure(model, tok, facts, paragraphs, tokens, args.variant, calibration_ids)
    before = measure(model, tok, facts, paragraphs, tokens, args.variant, calibration_ids)
    if before["tokens"] != after["tokens"]:
        raise ValueError("retention length changed")
    report = {
        "task": "transfer_smol" if args.transfer else "K_facts__open",
        "device": args.device,
        "variant": args.variant,
        "edit": info,
        "before": before,
        "after": after,
        "nll_change": after["nll"] - before["nll"],
    }
    print(report)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("model", "task", "wiki", "report"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument(
        "--variant", choices=("base", "stop", "replay", "controller", "precise"), default="base"
    )
    parser.add_argument("--build")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--transfer", action="store_true", help="SmolLM2 transfer, not an OpenWSP score"
    )
    args = parser.parse_args()
    if args.variant in ("controller", "precise") and not (args.build and args.tokenizer):
        parser.error("controller requires --build and --tokenizer")
    if args.report.exists():
        parser.error("report already exists")
    run(args)
