# SPDX-License-Identifier: Apache-2.0
"""Build the small plain-text fallback drive using only the standard library."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("LICENSE", "NOTICE", "portable/train.c", "portable/reader.py", "portable/README.md")
BOOKS = ("examples/base/signals.txt", "examples/references/field-notes.txt",
         "examples/references/workshop.txt", "examples/references/almanac.txt")


def build(dest):
    entries, pins = {}, {}
    for path in (*SOURCES, *BOOKS):
        name = Path(path).name
        data = (ROOT / path).read_text(encoding="utf-8").encode()
        entries[name] = data
        if path in BOOKS:
            pins[name] = hashlib.sha256(data).hexdigest()
    index = json.dumps(pins, indent=2, sort_keys=True).encode()
    entries["books.json"] = index
    with zipfile.ZipFile(dest, "x") as out:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo("Mindseed/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data)
    return {"books_sha256": hashlib.sha256(index).hexdigest(),
            "zip_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    print(json.dumps(build(parser.parse_args().zip)))
