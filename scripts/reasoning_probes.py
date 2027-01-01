# SPDX-License-Identifier: Apache-2.0
"""Out-of-domain deduction and state-tracking controls. No web access during scoring."""

import hashlib
import json
import re
import urllib.request

SOURCES = {
    "folio": [
        "Yale-LILY/FOLIO/5d7bb84c7edab3fb358e057d2807f19cf5cf5e2d/data/v0.0/folio-validation.jsonl",
        173456,
        "6922c988ef10987bd6545568ee8e63e897af80994591fa20539767da58f8e3d1",
    ],
    "navigate": [
        "suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/navigate.json",
        55163,
        "b7944dfd3c81da5c4815bd75b00d6fa3c64140823498e78ed496f4c3d36f7f0d",
    ],
    "objects": [
        "suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/tracking_shuffled_objects_three_objects.json",
        128736,
        "546cc7bf10c6a01a6a4c17ae28a4966485f21f29fd5d111f37858ec78e354f6b",
    ],
    "lies": [
        "suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/web_of_lies.json",
        52964,
        "3e60323f8514a107fdb4edf35f8832a9171c5a09c0eaa47823559de905e8ab8b",
    ],
}
TASKS = (*SOURCES, "lies-flipped")


def rows(folder, task, *, download=False):
    src, size, sha = SOURCES["lies" if task == "lies-flipped" else task]
    path = folder / (sha + ".json")
    if download and not path.exists():
        with urllib.request.urlopen("https://raw.githubusercontent.com/" + src, timeout=30) as f:
            data = f.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("unexpected reasoning file")
        with path.open("xb") as f:
            f.write(data)
    data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("corrupt reasoning file")
    if task == "folio":
        raw = [json.loads(line) for line in data.splitlines()]
    else:
        raw = json.loads(data)["examples"]
    if len(raw) != (204 if task == "folio" else 250):
        raise ValueError("wrong split")
    return raw


def flip(text):
    # A single chain of truth/negation statements. Flipping the initial
    # truth value reverses the final value regardless of the chain length.
    first, *links, query = text.split(". ")
    intro, name, predicate = re.fullmatch(r"(.+?: )(\w+) (lies|tells the truth)", first).groups()
    if not links:
        raise ValueError("expected chain")
    replacement = "lies" if predicate == "tells the truth" else "tells the truth"
    prev = name
    for link in links:
        speaker, subject = re.fullmatch(r"(\w+) says (\w+) (?:lies|tells the truth)", link).groups()
        if prev != subject:
            raise ValueError("unconnected chain")
        prev = speaker
    if query != "Does " + prev + " tell the truth?":
        raise ValueError("unexpected final question")
    return ". ".join([intro + name + " " + replacement, *links, query])


def example(task, row):
    if task == "folio":
        choices = ["True", "False", "Uncertain"]
        prompt = (
            "\n".join(row["premises"])
            + "\nQuestion: Is this conclusion true, false, or uncertain? "
            + row["conclusion"]
        )
        key = choices.index(row["label"])
    elif task == "objects":
        prompt, opts = row["input"].split("\nOptions:\n")
        choices = [line.split(") ", 1)[1] for line in opts.splitlines()]
        key = ["(A)", "(B)", "(C)"].index(row["target"])
    else:
        prompt = row["input"].split("\nOptions:")[0]
        choices = ["Yes", "No"]
        key = choices.index(row["target"])
        if task == "lies-flipped":
            prompt = flip(prompt)
            key = 1 - key
    return prompt + "\nAnswer:", choices, key
