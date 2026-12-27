# SPDX-License-Identifier: Apache-2.0
"""Build a private worker layer from exactly the three reviewed pack roots."""
import argparse
import io
import json
import tarfile
from pathlib import Path

from mindseed import pack


def layer(store, dest):
    catalog = json.loads((Path(__file__).resolve().parents[1] / "data/mix.json").read_bytes())
    seen = set()
    with tarfile.open(dest, "x") as archive:
        def add(name, data):
            info = tarfile.TarInfo("opt/mindseed-bases/" + name)
            info.size = len(data)
            info.mode = 0o444
            archive.addfile(info, io.BytesIO(data))

        for root in catalog["roots"].values():
            name = "manifests/" + root + ".json"
            manifest = pack.load(store / name, root)
            for entry in manifest["files"]:
                for h, size in pack.sizes(entry):
                    if h in seen:
                        continue
                    path = "chunks/" + h + ".zst"
                    data = pack.limited(store / path, size + 1024 * 1024)
                    pack.unpack_block(data, h, size).decode("utf-8")
                    add(path, data)
                    seen.add(h)
            add(name, pack.manifest_bytes(manifest))
    print(len(seen), "verified chunks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    layer(args.store, args.dest)
