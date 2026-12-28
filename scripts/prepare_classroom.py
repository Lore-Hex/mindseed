# SPDX-License-Identifier: Apache-2.0
"""Build the offline Classroom 1B challenger. Never overwrite the reference mix."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / d) for d in ("scripts", "src")]
import bench_8gpu
import cache_smol

from mindseed import local, mix, pack

ARC_SHA = "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74"
SECOND = ["smol", "fineweb-edu-dedup/train-00001-of-00234.parquet", 2_409_781_018,
          "042c3142b34e287b9e010f0caec83a0e5325a7332559de26229a4e83da9c3eea"]
M = 1024**2
TARGETS = {"arithmetic": 32*M, "khan": 21*M, "textbooks": 236*M,
           "python-edu": mix.TARGETS["python-edu"]}
TARGETS["web"] = 10**9 - sum(TARGETS.values())


def normalize(s):
    return " ".join(s.lower().split())


class Exclude:
    """Use only question stems, never labels or choices. Match full normalized questions."""

    def __init__(self, questions):
        self.questions = tuple(map(normalize, questions))
        # A short RE2 prefilter keeps the state table small enough for large batches.
        self.pattern = "|".join(re.escape(q[:16]) for q in self.questions)
        self.excluded = 0

    def filter(self, texts):
        import pyarrow as pa
        import pyarrow.compute as pc

        if not texts:
            return []
        normalized = list(map(normalize, texts))
        possible = pc.match_substring_regex(pa.array(normalized), self.pattern).to_pylist()
        kept = []
        for text, norm, maybe in zip(texts, normalized, possible, strict=True):
            if maybe and any(q in norm for q in self.questions):
                self.excluded += 1
            else:
                kept.append(text)
        return kept


def selected(table, kind, seen, exclude):
    import pyarrow.compute as pc

    columns = {"web": ["text", "metadata.score", "metadata.language_score",
                       "metadata.token_count"], "textbooks": ["text", "format"], "khan": ["text"]}
    for batch in table.iter_batches(columns=columns[kind], batch_size=2048):
        texts = batch.column("text")
        if kind == "web":
            meta = batch.column("metadata")
            size = meta.field("token_count")
            high = pc.and_(pc.greater_equal(meta.field("score"), 3.0),
                           pc.greater_equal(meta.field("language_score"), 0.80))
            texts = texts.filter(pc.and_(high, pc.and_(pc.greater_equal(size, 100),
                                                       pc.less_equal(size, 8500))))
        elif kind == "textbooks":
            texts = texts.filter(pc.starts_with(batch.column("format"), "textbook"))
        unique = []
        for text in texts.to_pylist():
            text = (text or "").strip()
            if not text or "\x00" in text or len(text) > 500_000:
                continue
            key = hashlib.sha256(text.encode()).digest()
            if key[0] < 4 or key in seen:
                continue
            seen.add(key)
            unique.append(text)
        if kept := exclude.filter(unique):
            yield kept


def held_pair(a, b):
    """Reserve both operand orders across operations and phrasings for unseen tests."""
    return (min(a, b) * 31 + max(a, b) * 17) % 11 == 0


def exercises():
    rng = random.Random(202612)
    while True:
        group = []
        for _ in range(256):
            lines = []
            for _ in range(16):
                while True:
                    n = rng.choice((20, 100, 1000))
                    a, b = rng.randrange(1, n), rng.randrange(1, n)
                    op = rng.randrange(4)
                    if op >= 2:
                        a, b = rng.randrange(2, 31), rng.randrange(2, 21)
                    if op == 1:
                        a, b = max(a, b), min(a, b)
                    if op == 3:
                        a = a*b
                    if not held_pair(a, b):
                        break
                symbol = "+-*/"[op]
                c = (a+b, a-b, a*b, a//b)[op]
                equation = f"{a} {symbol} {b} = {c}"
                obj = rng.choice(("books", "cards", "coins", "blocks", "apples", "pencils"))
                story = (f"I have {a} {obj} and get {b} more. How many do I have now?",
                         f"Of {a} {obj}, I give away {b}. How many are left?",
                         f"There are {a} boxes of {b} {obj} each. How many {obj} in total?",
                         f"Divide {a} {obj} equally among {b} people. How many does each get?")[op]
                lines.append(rng.choice((equation, f"Question: What is {a} {symbol} {b}? Answer: {c}.",
                                         f"Question: {story} Answer: {c} {obj}. {equation}.")))
            group.append("\n".join(lines))
        yield group


def verify(folder, *, books_only=False):
    spec = bench_8gpu.classroom_manifest(folder)
    if spec["targets"] != TARGETS or spec["arc_sha256"] != ARC_SHA:
        raise ValueError("unexpected recipe")
    for name, size in TARGETS.items():
        if books_only and name not in ("khan", "textbooks"):
            continue
        path = folder / (name + ".u16")
        if (path.is_symlink() or path.stat().st_size != 2 * (size + 1)
                or local.file_hash(path) != spec["sha256"][name]):
            raise ValueError(f"corrupt token stream: {name}")
    for name, key, limit in (("heldout.u16", "heldout_sha256", 3*8*1025*2),
                             ("tokenizer.model", "vocab_sha256", 1024**2)):
        if pack.digest(pack.limited(folder / name, limit)) != spec[key]:
            raise ValueError(f"corrupt {name}")
    return spec


def prepare(args):
    if args.output.exists():
        spec = verify(args.output)
        print(json.dumps({"root": spec["root"], "verified_cache_hit": True}))
        return

    import prepare_mix
    import pyarrow.parquet as pq
    import sentencepiece as spm

    base = mix.load(args.base, mix.MS50_ROOT)
    vocab = mix.verify(args.base, base)
    tokenizer = spm.SentencePieceProcessor(model_proto=vocab)
    if local.file_hash(args.arc) != ARC_SHA:
        raise ValueError("wrong ARC exclusion file")
    exclude = Exclude(pq.read_table(args.arc, columns=["question"])[0].to_pylist())
    sources = json.loads((REPO / "data/sources.json").read_bytes())
    sources["shards"]["fineweb-edu-1"] = SECOND
    khan = json.loads((REPO / "catalog.json").read_bytes())["snapshots"][
        "cosmopedia-khanacademy-0ae6ec63-v1"]
    sources["repositories"]["khan"] = [khan["repository"], khan["revision"]]
    sources["shards"]["khanacademy"] = ["khan", khan["path"], khan["size"], khan["sha256"]]
    seen = set()

    def groups(name):
        if name == "arithmetic":
            yield from exercises()
            return
        files = {"textbooks": ["cosmopedia-v2"], "khan": ["khanacademy"],
                 "web": ["fineweb-edu-dedup", "fineweb-edu-1"]}
        for key in files[name]:
            table = cache_smol.shard(key, sources, args.shards, offline=not args.fetch)
            yield from selected(table, name, seen, exclude)

    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for filename in ("heldout.u16", "tokenizer.model", "python-edu.u16"):
        shutil.copyfile(args.base / filename, out / filename)
    hashes = {"python-edu": base["sha256"]["python-edu"]}
    for name in ("web", "textbooks", "khan", "arithmetic"):
        path = out / (name + ".u16")
        hashes[name] = prepare_mix.tokenize(tokenizer, groups(name), path, TARGETS[name],
                                            args.threads)
    spec = {"format": "mindseed/classroom-1b-v1", "base_root": base["root"],
            "targets": TARGETS, "sha256": hashes, "vocab_sha256": base["vocab_sha256"],
            "heldout_sha256": base["heldout_sha256"], "arc_sha256": ARC_SHA,
            "excluded_questions_docs": exclude.excluded}
    spec["root"] = pack.digest(pack.canonical(spec))
    pack.atomic(out / "mix.json", pack.canonical(spec))
    verify(out)
    print(json.dumps(spec, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--shards", required=True, type=Path)
    p.add_argument("--arc", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--fetch", action="store_true", help="allow pinned public shard downloads")
    prepare(p.parse_args())
