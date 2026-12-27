# SPDX-License-Identifier: Apache-2.0
"""Stage deterministic nonrepeating contexts from the verified local Education 1B mix."""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np

from mindseed import local, mix, pack

ROOT = "774c803a8379a2866d413b7ea4675b51b15d71cf83608bd18e79ad46b4369512"


def prepare(folder, dest):
    manifest = mix.load(folder, ROOT)
    vocab = mix.verify(folder, manifest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    streams = {n: np.memmap(folder / (n + ".u16"), dtype="<u2", mode="r")
               for n in mix.TARGETS}
    windows = mix.batches(streams, mix.TARGETS, 16, 1024, 42)
    path = dest / "windows.u16"
    with path.open("xb") as out:
        for rows, counts in islice(windows, 2048):
            if counts != [1024] * 16 or rows.max() >= 25600:
                raise ValueError("wrong token ranges")
            out.write(rows.astype("<u2").tobytes())
    if path.stat().st_size != 2048 * 16 * 1025 * 2:
        raise ValueError("incomplete source")
    pack.atomic(dest / "tokenizer.model", vocab)
    print(local.file_hash(path), pack.digest(vocab))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.folder, args.dest)
