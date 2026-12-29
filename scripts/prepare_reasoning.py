# SPDX-License-Identifier: Apache-2.0
"""Build bounded, public training overlays locally; never fetch or export a model."""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_extract as extract
import prepare_reader as reader

from mindseed import local, mix, pack

INPUTS = Path(__file__).with_name("reasoning_inputs.json")
EXTRA_INPUTS = Path(__file__).with_name("format200_inputs.json")
ARC = "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"
FORMAT = {"tutorial": 60_000_000, "faq": 40_000_000}
REASON = {"ropes": 3_000_000, "drop": 6_000_000, "hotpot": 15_000_000}
WORDS = re.compile(r"[a-z0-9]+")
WIDTH = reader.WIDTH


def words(s):
    return WORDS.findall(s.lower())


class Holdout:
    """Filter additions against normalized questions and 13-word passage overlaps."""
    def __init__(self, texts):
        import ahocorasick

        self.index = ahocorasick.Automaton()
        for text in texts:
            parts = words(text)
            n = min(13, len(parts))
            if n < 3:
                continue
            for i in range(len(parts) - n + 1):
                self.index.add_word(" " + " ".join(parts[i:i+n]) + " ", True)
        self.index.make_automaton()

    def matches(self, text):
        return next(self.index.iter(" " + " ".join(words(text)) + " "), None) is not None


def exclusions(dev, arc):
    import pyarrow.parquet as pq

    if local.file_hash(arc) != ARC:
        raise ValueError("wrong ARC-Easy evaluation file")
    refs = set(pq.read_table(arc, columns=["question"]).column(0).to_pylist())
    for prompt, _ in reader.questions(dev, dev=True):
        passage, _, question = prompt.rpartition("\nQuestion: ")
        refs.add(passage.partition("] ")[2])
        refs.add(question.removesuffix("\nAnswer:"))
    return Holdout(sorted(refs))


def rows(folder, kind, *, extra=False):
    import pyarrow.parquet as pq

    inputs = EXTRA_INPUTS if extra else INPUTS
    prefix = "extra-" + kind if extra else kind
    for name, record in sorted(json.loads(inputs.read_bytes()).items()):
        if not name.startswith(prefix):
            continue
        path = folder / name
        if path.is_symlink() or local.file_hash(path) != record["sha256"]:
            raise ValueError("unverified input: " + name)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()


def rewrite(row, kind):
    results = row["rollout_results"]
    if not results or results[0]["finish_reason"] != "stop" or row["language"] != "en":
        return
    text = (results[0]["text"] or "").strip()
    if len(text) < 240 or text.endswith("?") or len(text) > 6800:
        return
    if kind == "faq" and ("?" not in text or len(text.split("?", 1)[1].strip()) < 60):
        return
    shared = set(words(text)).intersection(words(row["text"]))
    if sum(len(w) >= 6 for w in shared) < 3:
        return
    return text


def question(row, kind, rng):
    if kind == "ropes":
        title = "Situation"
        context = row["background"].strip() + "\n" + row["situation"].strip()
        answers = row["answers"]["text"]
    elif kind == "drop":
        title = "Passage"
        context = row["passage"].strip()
        answers = row["answers_spans"]["spans"]
        if len(answers) != 1:
            return
    else:
        facts = row["supporting_facts"]
        doc = row["context"]
        paragraphs = dict(zip(doc["title"], doc["sentences"], strict=True))
        required = sorted(set(facts["title"]))
        extras = sorted(set(paragraphs) - set(required))
        if len(required) < 2 or not extras:
            return
        for name, number in zip(facts["title"], facts["sent_id"], strict=True):
            if name not in paragraphs or not 0 <= number < len(paragraphs[name]):
                return
        titles = [*required, rng.choice(extras)]
        rng.shuffle(titles)
        title = "Documents"
        context = "\n".join(name + ": " + " ".join(paragraphs[name]) for name in titles)
        answers = [row["answer"]]
    if not answers or not answers[0].strip() or not context or not row["question"].strip():
        return
    return f"[{title}] {context}\nQuestion: {row['question'].strip()}\nAnswer:", answers[0].strip()


def unique_examples(folder, kind, holdout, seen, stats, *, extra=False):
    rng = random.Random(42)
    for row in rows(folder, kind, extra=extra):
        stats["considered"] += 1
        if kind in FORMAT:
            text = rewrite(row, kind)
            if not text:
                stats["quality"] += 1
                continue
            example = text, ""
            identity = row["id"]
        else:
            example = question(row, kind, rng)
            if not example:
                stats["quality"] += 1
                continue
            identity = row.get("id") or row["query_id"]
        fingerprint = hashlib.sha256(example[0].encode()).digest()
        if identity in seen or fingerprint in seen:
            stats["duplicate"] += 1
            continue
        if holdout.matches(example[0]) or (kind in FORMAT and holdout.matches(row["text"])):
            stats["overlap"] += 1
            continue
        seen.update((identity, fingerprint))
        yield example


def encoded(tok, examples, kind, stats):
    for chunk in batched(examples, 512):
        prompts, answers = zip(*chunk, strict=True)
        prefixes = tok.encode(list(prompts), add_bos=True, add_eos=kind in FORMAT, num_threads=4)
        labels = (tok.encode(list(answers), add_eos=True, num_threads=4)
                  if kind in REASON else [[]] * len(chunk))
        for prompt, answer in zip(prefixes, labels, strict=True):
            if len(prompt) + len(answer) > WIDTH:
                stats["too_long"] += 1
                continue
            ids = np.asarray(prompt + answer, dtype="<u2")
            ids[len(prompt):] += extract.FLAG
            yield ids


def select(examples, budget, stats, passes):
    """Select complete documents; replace a final record if needed to fit exactly."""
    chosen, bank = [], []
    remaining = budget
    for epoch in range(passes):
        for ids in (examples if not epoch else bank):
            n = len(ids)
            if not epoch and passes > 1:
                bank.append(ids)
            if n <= remaining:
                chosen.append(ids)
                remaining -= n
            elif remaining < WIDTH:
                for i in range(len(chosen)-1, max(-1, len(chosen)-2049), -1):
                    if n - len(chosen[i]) == remaining:
                        chosen[i] = ids
                        remaining = 0
                        break
            if remaining == 0:
                stats["targets"] = budget
                stats["examples"] = len(chosen)
                stats["passes_started"] = epoch + 1
                return chosen
    raise ValueError(f"insufficient complete examples: missing {remaining} targets")


def prepare(base, folder, dev, arc, output, targets, *, original_inputs=None):
    import sentencepiece as spm

    tok = spm.SentencePieceProcessor(model_proto=mix.verify(base, mix.load(base, mix.MS50_ROOT)))
    holdout = exclusions(dev, arc)
    output.mkdir(mode=0o700, exist_ok=False)
    seen, docs, report = set(), [], {}
    if original_inputs is not None:
        # Exclude even the unused tails of the original shards. The two views
        # of a FinePhrase source can have different text but the same source ID.
        for kind in FORMAT:
            for row in rows(original_inputs, kind):
                seen.add(row["id"])
                if text := rewrite(row, kind):
                    seen.add(hashlib.sha256(text.encode()).digest())
    for kind, budget in targets.items():
        stats = Counter()
        examples = unique_examples(folder, kind, holdout, seen, stats, extra=original_inputs is not None)
        samples = encoded(tok, examples, kind, stats)
        docs.extend(select(samples, budget, stats, 1 if kind in FORMAT else 3))
        report[kind] = dict(stats)
        print(kind, report[kind], flush=True)
    random.Random(42).shuffle(docs)
    windows = reader.group(docs)
    path = output / "overlay.u16"
    with path.open("xb") as out:
        for window in windows:
            data = np.concatenate(window)
            row = np.full(WIDTH, 65535, dtype="<u2")
            row[:len(data)] = data
            out.write(row)
    report.update(sha256=local.file_hash(path), windows=len(windows))
    pack.atomic(output / "report.json", pack.canonical(report))
    print(report["sha256"], len(windows), flush=True)


def placements(plan, sources, lengths, n_format, n_reason, *, extend=False):
    """Match Extract slots; remove exactly 24M whole late SQuAD labels, not short contexts."""
    kinds, _, valid = plan
    rng = np.random.default_rng(42)
    web = np.flatnonzero((kinds == sources.index(reader.WEB)) & (valid == WIDTH))
    web = rng.permutation(web)
    fmt = web[:n_format]
    qa = np.flatnonzero(kinds == sources.index(reader.QA))
    if len(qa) != len(lengths) or len(fmt) != n_format:
        raise ValueError("unexpected Extract schedule")
    if extend:
        extra = web[n_format:n_format + n_reason]
        if len(extra) != n_reason:
            raise ValueError("not enough full web windows for Format 200")
        return fmt, extra
    # 23,430 full windows plus 8 windows of 960 real labels (the rest is web fill).
    pool = np.arange(len(qa)) >= 7497 + 12317
    remove = np.concatenate([rng.permutation(np.flatnonzero(pool & (lengths == width)))[:n]
                             for width, n in ((1024, 23430), (960, 8))])
    if lengths[remove].sum() != sum(REASON.values()) or len(remove) > n_reason:
        raise ValueError("cannot make the exact reading substitution")
    remaining = web[n_format:]
    late = remaining[remaining >= (len(kinds) * 7 // 10) * kinds.shape[1]]
    slots = np.concatenate((qa[remove], late[:n_reason - len(remove)]))
    if len(slots) != n_reason:
        raise ValueError("not enough late windows")
    return fmt, rng.permutation(slots)


def swap(ids, rank, slots, data):
    """One rank owns a contiguous 16-window slice of every global update."""
    import bench_8gpu as gpu

    step, column = divmod(slots, gpu.ROWS * gpu.GPUS)
    mine = column // gpu.ROWS == rank
    ids[step[mine], column[mine] % gpu.ROWS, 1:] = data[mine]


def build_ranks(base, books, qa, original, folder, output, *, extension=None):
    import bench_8gpu as gpu
    import bench_reader as bench

    spec = json.loads(pack.limited(qa / "mix.json", 65536))
    if spec.pop("root") != extract.ROOT or pack.digest(pack.canonical(spec)) != extract.ROOT:
        raise ValueError("wrong Extract manifest")
    if local.file_hash(qa / "extract.u16") != spec["sha256"]:
        raise ValueError("wrong Extract examples")
    lengths = (np.fromfile(qa / "extract.u16", "<u2").reshape(-1, WIDTH) != 65535).sum(axis=1)
    targets, _ = bench.recipe(books, None)
    targets[reader.QA] = len(lengths) * WIDTH
    targets[reader.WEB] -= targets[reader.QA]
    _, plan = bench.schedule(targets, gpu.ROWS * gpu.GPUS)
    manifest = mix.load(base, mix.MS50_ROOT)
    mix.verify(base, manifest)
    web = np.memmap(base / (reader.WEB + ".u16"), mode="r", dtype="<u2")
    # Continue beyond both the original web windows and their QA gap fillers.
    offset = targets[reader.WEB] + targets[reader.QA] - int(lengths.sum()) + 1
    overlays = []
    second = (extension, FORMAT) if extension is not None else (folder / "reason", REASON)
    for directory, counts in ((folder / "format", FORMAT), second):
        path = directory / "overlay.u16"
        report = json.loads(pack.limited(path.with_name("report.json"), 65536))
        if local.file_hash(path) != report["sha256"]:
            raise ValueError("changed overlay")
        data = np.fromfile(path, "<u2").reshape(-1, WIDTH)
        gap = data == 65535
        if np.count_nonzero(~gap) != sum(counts.values()):
            raise ValueError("wrong overlay budget")
        end = offset + int(gap.sum())
        data[gap] = web[offset:end]
        offset = end
        if data.max() >= extract.FLAG * (1 if counts == FORMAT else 2):
            raise ValueError("unexpected token marker")
        overlays.append(data)
    slots = placements(plan, sorted(targets), lengths, *map(len, overlays), extend=extension is not None)
    names = ("format", "format-200" if extension is not None else "reason")
    for name in names:
        dest = output / name
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        for filename in ("mix.json", "heldout.u16", "tokenizer.model"):
            pack.atomic(dest / filename, pack.limited(base / filename, 1024**2))
    digests = {name: [] for name in names}
    total = 0
    for rank in range(gpu.GPUS):
        ids, valid = gpu.stage_cached(original, {"root": gpu.public_root("extract")}, rank, gpu.STEPS)
        total += int(valid.sum())
        # The second treatment inherits the identical format windows from the first.
        for name, locations, data in zip(names, slots, overlays, strict=True):
            swap(ids, rank, locations, data)
            path = output / name / f"rank-{rank}.bin"
            with path.open("xb") as fh:
                fh.write(valid)
                fh.write(ids)
            digests[name].append(local.file_hash(path))
    if total != gpu.BUDGET:
        raise ValueError("expected one billion targets")
    for name in names:
        checks = pack.canonical(digests[name])
        digest = pack.digest(checks)
        if name in gpu.PUBLIC_RANKS and digest != gpu.PUBLIC_RANKS[name]:
            raise ValueError("unapproved rebuilt ranks")
        pack.atomic(output / name / "ranks.json", checks)
        print(name, total, digest)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="variant")
    for name in ("format", "reason", "extend", "ranks"):
        entry = sub.add_parser(name)
        if name == "extend":
            entry.add_argument("--original-inputs", required=True, type=Path)
        if name == "ranks":
            entry.add_argument("--extension", type=Path)
        sources = ("books", "qa", "original") if name == "ranks" else ("dev", "arc")
        for arg in ("base", "folder", *sources, "output"):
            entry.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.variant == "ranks":
        build_ranks(args.base, args.books, args.qa, args.original, args.folder, args.output,
                    extension=args.extension)
    else:
        prepare(args.base, args.folder, args.dev, args.arc, args.output,
                REASON if args.variant == "reason" else FORMAT,
                original_inputs=getattr(args, "original_inputs", None))
