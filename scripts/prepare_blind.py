# SPDX-License-Identifier: Apache-2.0
"""Build a bank of complete contrast pairs offline, not on paid GPUs."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np
import sentencepiece as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_blind import checked, mix

PLAN = {
    "prose": (180, 90, 30),
    "execute": (100, 100, 40),
    "evidence": (60, 90, 50),
    "systems": (40, 90, 60),
    "revision": (20, 30, 20),
}
M = 10**6
INDEX = np.dtype(
    [("identity", "V16"), ("a", "V16"), ("b", "V16"), ("offset", "<u8"), ("n", "<u2"), ("m", "<u2")]
)


def fingerprint(b):
    return sha256(b).digest()[:16]


def generate(args):
    from blind_curriculum import pairs

    cache, family, phase = args
    src = cache / "ms-50m-1b"
    pin = mix.load(src, mix.MS50_ROOT)["vocab_sha256"]
    tok = sp.SentencePieceProcessor(model_file=str(checked(src / "tokenizer.model", pin)))
    path = cache / "blind1b/bank" / f"{family}-{phase}.u16"
    target = PLAN[family][phase] * M
    seed = 1000 * list(PLAN).index(family) + phase + 42
    it = pairs(family, phase, seed)
    index, seen = [], set()
    n = generated = 0
    with path.open("xb") as out:
        while n < target * 106 // 100:
            batch = []
            for key, a, b in islice(it, 512):
                generated += 1
                k = fingerprint(str(key).encode())
                if k not in seen and a != b:
                    seen.add(k)
                    batch.append((k, a, b))
            if generated > target // 20 or not batch:
                raise ValueError(f"synthetic bank exhausted: {family} {phase} {n} {generated}")
            seqs = tok.encode(
                [t for _, a, b in batch for t in (a, b)], add_bos=True, add_eos=True, num_threads=1
            )
            for (key, _, _), a, b in zip(batch, seqs[::2], seqs[1::2], strict=True):
                if (
                    not (12 <= len(a) <= 510 and 12 <= len(b) <= 510)
                    or tok.unk_id() in a
                    or tok.unk_id() in b
                    or a == b
                ):
                    continue
                data = np.asarray(a + b, dtype="<u2").tobytes()
                left, right = fingerprint(data[: 2 * len(a)]), fingerprint(data[2 * len(a) :])
                if left in seen or right in seen:
                    continue
                index.append((key, left, right, n, len(a), len(b)))
                seen.update((left, right))
                out.write(data)
                n += len(a) + len(b)
    np.asarray(index, dtype=INDEX).tofile(path.with_suffix(".idx"))
    return family, phase, generated, len(index), n


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    (args.cache / "blind1b/bank").mkdir(parents=True, exist_ok=False)
    jobs = [(args.cache, f, i) for f in PLAN if f != "prose" for i in range(3)]
    jobs.sort(key=lambda job: -PLAN[job[1]][job[2]])
    with ProcessPoolExecutor(args.workers) as pool:
        pending = [pool.submit(generate, job) for job in jobs]
        for task in as_completed(pending):
            print(task.result(), flush=True)
