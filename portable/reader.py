# SPDX-License-Identifier: Apache-2.0
"""Standalone source drive: checked excerpts with no packages, model or network."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

FILES = ("signals.txt", "field-notes.txt", "workshop.txt", "almanac.txt")
STOP = {"a", "an", "the", "what", "which", "when", "how", "is", "are", "can",
        "to", "of", "at", "on", "in", "do", "you"}


def load(root, pin):
    def read(name):
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024**2:
            raise ValueError("expected small regular text files")
        return path.read_bytes()

    index = read("books.json")
    if hashlib.sha256(index).hexdigest() != pin:
        raise ValueError("wrong book index")
    hashes = json.loads(index)
    docs = {}
    for name in FILES:
        data = read(name)
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError("book digest mismatch")
        docs[name] = data
    return docs


def terms(s):
    return set(re.findall(r"\w+", s.casefold())) - STOP


def search(docs, question):
    words = terms(question)
    if not words:
        return
    for name, data in docs.items():
        if name == "signals.txt":
            continue  # Training text is never evidence.
        start = 0
        for line in data.splitlines(keepends=True):
            raw = line.rstrip(b"\r\n")
            text = raw.decode("utf-8")
            if words <= terms(text):
                yield {"source": name, "start": start, "end": start+len(raw), "text": text}
            start += len(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin", help="independently supplied SHA-256 of books.json")
    p.add_argument("question", nargs="?")
    args = p.parse_args()
    docs = load(Path(__file__).resolve().parent, args.pin)
    if args.question:
        print(json.dumps({"excerpts": list(search(docs, args.question))}))
    else:
        sys.stdout.buffer.write(docs["signals.txt"])
