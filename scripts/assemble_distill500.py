# SPDX-License-Identifier: Apache-2.0
"""Select 500M new, complete lessons. Preserve the remaining half of Trace."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distill500 as distill
from distill500 import fetch, local, pack, reading
from relay_reader import MARK, base, bridge, read_frames

PREVIOUS = json.loads((base.published.META / "trace-reader/inputs.json").read_bytes())
RECIPE = "format-distill500"
NEW = {"tutorial": 245_000_000, "faq": 230_000_000, "cards": 25_000_000}
KEPT = {"fineweb-edu-dedup": 85_000_000, "cosmopedia-v2": 71_396_688}
HOST_LIMIT = 250_000


def prior(cache):
    """Load every previous record, even the ones not going into the new pack."""
    published = cache / "published-billion"
    balanced = cache / "balanced-reader"
    files = [
        (published / "dense/records.u16", bridge.SOURCE["dense"]),
        (published / "synth.u16", bridge.SOURCE["synth"]),
        (balanced / "extra-qa.u16", bridge.SOURCE["extra_qa"]["sha256"]),
    ]
    folders = {
        "direct": "relay",
        "join": "relay",
        "rivals": "relay",
        "search": "relay",
        "contrast": "contrast",
    }
    for name, spec in PREVIOUS["sections"].items():
        folder = cache / (folders.get(name, "trace") + "-reader")
        files.append((folder / (name + ".u16"), spec["sha256"]))
    pinned = [np.memmap(reading.checked(p, h), dtype="<u2", mode="r") for p, h in files]
    prose = {}
    for name, n in PREVIOUS["background"].items():
        pin = bridge.SOURCE["background"][name]["sha256"]
        prose[name] = bridge.education(balanced / (name + ".u16"), pin, n)
    return pinned, prose


def exact(stream, quota):
    """Take a ranked prefix, then solve the small remainder using whole records."""
    left = quota
    choices = {0: []}
    for n, record in stream:
        if not 2 <= n <= distill.WIDTH:
            raise ValueError("invalid record length")
        if left > 2048:
            yield record
            left -= n
            continue
        for total, part in list(choices.items()):
            if total + n <= left and total + n not in choices:
                choices[total + n] = [*part, record]
        if left in choices:
            yield from choices[left]
            return
    raise ValueError(f"not enough whole records, still need {left} targets")


def load_candidates(root, kind):
    """Entries must be in source manifest order, not download or screening order."""
    folder = root / ("cards" if kind == "cards" else "screen")
    source = "faq" if kind == "cards" else kind
    arrays, records, keys = [], [], []
    totals = Counter()
    for item in fetch.entries():
        if not item["path"].startswith(source + "/"):
            continue
        key = item["sha256"]
        meta = json.loads((folder / (key + ".json")).read_bytes())
        index = reading.checked(folder / (key + ".idx"), meta["index"])
        data = reading.checked(folder / (key + ".u16"), meta["sha256"])
        rows = np.fromfile(index, dtype=distill.INDEX)
        if (
            meta["path"] != item["path"]
            or meta["eligible"] != len(rows)
            or int(rows["n"].sum()) != meta["eligible_tokens"]
            or data.stat().st_size != 2 * meta["eligible_tokens"]
        ):
            raise ValueError("screening metadata mismatch")
        arrays.append(rows)
        records.append(np.memmap(data, mode="r", dtype="<u2"))
        keys.append(key)
        totals.update({k: v for k, v in meta.items() if isinstance(v, int)})
    arrays_index = np.repeat(np.arange(len(arrays)), [len(a) for a in arrays])
    return np.concatenate(arrays), arrays_index, records, keys, dict(totals)


class Unique:
    def __init__(self, old):
        self.beginnings = {distill.fingerprint((doc[:32] % MARK).tobytes()) for doc in old}
        self.parents = set()
        self.starts = set()
        self.by_host = Counter()

    def accept(self, row, ids):
        domain = row["domain"].tobytes()
        if self.by_host[domain] + len(ids) > HOST_LIMIT:
            return "domain_cap"
        parent, identity, opening = (row[k].tobytes() for k in ("parent", "id", "opening"))
        if parent in self.parents or identity in self.parents:
            return "same_source"
        prefix = distill.fingerprint((ids[:32] % MARK).tobytes())
        if prefix in self.beginnings or opening in self.starts:
            return "repeated_opening"
        self.by_host[domain] += len(ids)
        self.parents.update((parent, identity))
        self.beginnings.add(prefix)
        self.starts.add(opening)
        return None


def style_signal(stream, tok):
    """Prefer distinct explanatory and science anchors, not keyword frequency."""
    starts = np.flatnonzero(stream == 1)
    if not len(starts) or starts[0] or stream.max() >= MARK:
        raise ValueError("expected unweighted teacher documents")
    scores = np.zeros(len(starts), dtype="<i4")
    for vocabulary, value in ((base.SCIENCE, 24), (base.EXPLAIN, 38)):
        tokens = sorted({ids[0] for word in vocabulary if len(ids := tok.encode(word)) == 1})
        if len(tokens) > 64:
            raise ValueError("anchor mask overflow")
        lookup = np.zeros(MARK, dtype=np.uint64)
        for bit, token in enumerate(tokens):
            lookup[token] = 1 << bit
        presence = np.bitwise_or.reduceat(lookup[stream], starts)
        scores += value * np.minimum(6, np.bitwise_count(presence).astype("<i4"))
    noise = {"www", "http", "https", "html", "@", "|", "_", "{", "}", "\u00a9"}
    symbols = np.array([tok.id_to_piece(i).lstrip(chr(9601)) in noise for i in range(MARK)])
    scores -= 55 * np.minimum(10, np.add.reduceat(symbols[stream], starts)).astype("<i4")
    return scores


def choose(root, kind, unique, output, ledger, tok):
    table, indices, records, keys, screened = load_candidates(root, kind)
    rejected = Counter()
    if kind != "cards":
        style = np.concatenate([style_signal(stream, tok) for stream in records])
        table["score"] += style
        screened["style_sum"] = int(style.sum())
    screened["score_sum"] = int(table["score"].sum())
    screened["edu_sum"] = int(table["edu"].sum())
    screened["support_sum"] = int(table["support"].sum())

    def eligible():
        for i in np.argsort(-table["score"], kind="stable"):
            row = table[i]
            shard = indices[i]
            start, n = int(row["offset"]), int(row["n"])
            doc = records[shard][start : start + n]
            if (
                len(doc) != n
                or n < 32
                or doc[0] != 1
                or doc[-1] % MARK != 2
                or doc.max() >= 2 * MARK
            ):
                raise ValueError("incomplete or invalid lesson")
            reason = unique.accept(row, doc)
            if reason:
                rejected[reason] += 1
                continue
            yield n, (row, doc, keys[shard], i)

    total = Counter()
    lineage = hashlib.sha256()
    for row, doc, key, i in exact(eligible(), NEW[kind]):
        output.write(len(doc).to_bytes(2, "little"))
        output.write(doc.tobytes())
        source = bytes.fromhex(key) + int(row["row"]).to_bytes(4, "little")
        lineage.update(source)
        ledger.write(source)
        total["lessons"] += 1
        total["targets"] += len(doc)
        total["weighted"] += int(np.count_nonzero(doc >= MARK))
        total["parent_tokens"] += int(row["original"])
        total["score_sum"] += int(row["score"])
        total["support_sum"] += int(row["support"])
        total["edu_sum"] += int(row["edu"])
        if kind == "cards":
            total["boosted"] += int(doc[-1] >= MARK)
        else:
            total["style_sum"] += int(style[i])
    if total["targets"] != NEW[kind]:
        raise ValueError("incorrect lesson budget")
    return {
        "screened": screened,
        "excluded_in_ranking": dict(rejected),
        "selection_sha256": lineage.hexdigest(),
        **total,
    }


def build(cache, root, out):
    pinned, prose = prior(cache)
    old = chain.from_iterable([*(read_frames(a) for a in pinned), *prose.values()])
    unique = Unique(old)
    print("prior opening index", len(unique.beginnings), flush=True)
    out.mkdir(mode=0o700, exist_ok=False)
    tok = distill.sp.SentencePieceProcessor(
        model_file=str(
            reading.checked(cache / "ms-50m-1b/tokenizer.model", base.published.VOCAB_PIN)
        )
    )
    path = out / "lessons.u16"
    sections = {}
    ledger_path = out / "sources.bin"
    with path.open("xb") as output, ledger_path.open("xb") as ledger:
        for kind in NEW:
            sections[kind] = choose(root, kind, unique, output, ledger, tok)
            print(kind, sections[kind]["lessons"], sections[kind]["targets"], flush=True)
    background = []
    for k, n in KEPT.items():
        background.extend(
            exact(((len(doc), doc) for doc in prose[k] if len(doc) <= distill.WIDTH), n)
        )
    lessons = np.memmap(path, mode="r", dtype="<u2")
    result = base.pack_rows(
        out / RECIPE,
        cache / "balanced-reader/format-balanced1b",
        np.concatenate([*pinned, lessons]),
        background,
    )
    expected = PREVIOUS["run"]["marked"] + sum(r["weighted"] for r in sections.values())
    if (
        expected >= 4_000_000
        or result["run"]["marked"] != expected
        or result["run"]["targets"] != base.gpu.BUDGET
        or sum(NEW.values()) != distill.BUDGET
    ):
        raise ValueError("target budget mismatch")
    # Cards reuse the FAQ scan. Never count the same source population twice.
    total = sum(sections[k]["screened"]["source_tokens"] for k in ("faq", "tutorial"))
    data = {
        "format": "mindseed/distill500-v1",
        "trace": PREVIOUS["run"]["sha256"],
        "source_ledger_sha256": local.file_hash(ledger_path),
        "sources": local.file_hash(fetch.MANIFEST),
        "source_tokens_reported": total,
        "new_targets": sum(NEW.values()),
        "retained_background": KEPT,
        "lessons_sha256": local.file_hash(path),
        "sections": sections,
        **result,
    }
    pack.atomic(out / "inputs.json", pack.canonical(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "root", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    build(args.cache, args.root, args.out)


if __name__ == "__main__":
    main()
