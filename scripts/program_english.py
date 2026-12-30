# SPDX-License-Identifier: Apache-2.0
"""Write a serial circuit from English, then test/repair with visible examples."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuit_search as search
import dial_writer as dial
import revise_machine as rev
from revise_machine import im, spec


def symbols(left, right):
    if not 0 < len(left) == len(right) <= 256 or set(left + right) - {"0", "1"}:
        raise ValueError("give two equal-width binary strings, at most 256 bits")
    return tuple(2 * int(a) + int(b) for a, b in zip(left[::-1], right[::-1], strict=True))


def check_file(path):
    # Each row: two three-bit input strings and the expected output. All bits
    # shown in conventional order. These labels are never sent to the reader.
    tests = {}
    for line in path.read_text().splitlines():
        a, b, c = line.split()
        if len(a) != 3 or len(c) != 3 or set(c) - {"0", "1"}:
            raise ValueError("expected three-bit test vectors")
        inputs = symbols(a, b)
        for i in (1, 2, 3):
            key = inputs[:i]
            digit = int(c[-i])
            if tests.setdefault(key, digit) != digit:
                raise ValueError("inconsistent output for identical prefix")
    if len(tests) != 84:
        raise ValueError("expected complete coverage of three-bit pairs")
    return torch.tensor(
        [2 * tests[k] - 1 for n in (1, 2, 3) for k in itertools.product(range(4), repeat=n)]
    )[None]


def reference(path):
    data = json.loads(path.read_text())
    if not isinstance(data, list) or len(data) != 4 or not isinstance(data[0], list):
        raise ValueError("expected four input columns")
    size = len(data[0])
    for col in data:
        if not isinstance(col, list) or not 1 <= size <= 8 or len(col) != size:
            raise ValueError("expected 1-8 states per column")
        for entry in col:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or any(type(v) is not int for v in entry)
                or entry[0] not in (0, 1)
                or not 0 <= entry[1] < size
            ):
                raise ValueError("expected [bit, next state]")
    return torch.tensor([data])


def execute(weights, inputs):
    """Only the private numeric artifact is needed after compilation."""
    if weights.shape == (1, 259):
        cells = dial.hard(weights)
    elif weights.ndim == 2 and weights.size(1) == 98 and 1 <= len(weights) <= 3:
        cells = rev.hard(weights)
    else:
        raise ValueError("invalid compiled program shape")
    states = [0] * len(cells)
    output = []
    for symbol in inputs:
        right = symbol % 2
        for i, cell in enumerate(cells):
            bit, states[i] = cell[symbol, states[i]].tolist()
            symbol = 2 * bit + right
        output.append(str(bit))
    return "".join(reversed(output))


@torch.no_grad()
def program(args):
    from safetensors.torch import save

    inputs = symbols(args.left, args.right)
    lines = []
    for path in args.spec:
        batch = [s.strip() for s in path.read_text().splitlines() if s.strip()]
        if len(batch) != (16 if args.dial else 8):
            raise ValueError("expected one sentence for each condition")
        lines.extend(batch)
    cases = None
    if args.reference:
        cases = reference(args.reference)
    elif args.checks:
        cases = check_file(args.checks)
    base, _ = im.m.load_core(args.build, args.tokenizer, args.device)
    tok = spec.tokenizer(args.tokenizer)
    if args.dial:
        reader = rev.restore(
            dial.DialWriter(base.core).to(args.device), args.dial, args.build, "dial"
        )
        enc = spec.encode(base.core, tok, lines, args.device, lexical=True)
        draft = reader(enc[None])[2].reshape(1, 1, -1).cpu()
        head = dial.DialSearch(reader)
        propose, render = head.propose, head.render
    else:
        reader, varied = rev.load_language(base.core, args.english, args.build, args.device)
        enc = spec.encode(base.core, tok, lines, args.device, lexical=varied)
        draft = reader(enc.reshape(len(args.spec), 8, -1)).cpu()[None]
        render = search.visible
        if cases is not None:
            repair = rev.load_repair(base.core, args.repair, args.build, args.device)

            def propose(*a):
                return search.alternatives(repair, *a, localize=True)

    if cases is not None:
        draft, ok, report = search.run(
            draft,
            cases,
            propose,
            render,
            args.device,
            history=True,
            rounds=args.rounds,
            width=args.width,
            confidence=len(args.spec) > 1,
        )
        if not ok.item():
            raise SystemExit("Verification failed. No output circuit saved or executed.")
        print("Verified. Revisions:", len(report["curve"]) - 1)
    else:
        print("Unverified draft. No examples supplied.")
    weights = head.weights(draft) if args.dial else draft[0]
    print("Output:", execute(weights, inputs))
    if args.save:
        with args.save.open("xb") as f:
            f.write(save({"weights": weights.contiguous()}))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", required=True, type=Path)
    writer = p.add_mutually_exclusive_group(required=True)
    writer.add_argument("--english", type=Path)
    writer.add_argument("--dial", type=Path)
    p.add_argument("--spec", action="append", required=True, type=Path)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--repair", type=Path)
    check = p.add_mutually_exclusive_group()
    check.add_argument("--checks", type=Path)
    check.add_argument("--reference", type=Path)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    verified = bool(args.checks or args.reference)
    if len(args.spec) > (1 if args.dial else 3):
        p.error("use one --spec for a dial or up to three for a cascade")
    if args.checks and (args.dial or len(args.spec) != 1):
        p.error("use --reference instead of --checks for a dial or cascade")
    if (
        bool(args.repair) != bool(args.english and verified)
        or not 0 <= args.rounds <= 16
        or not len(args.spec) <= args.width <= 16
    ):
        p.error("provide --repair for verified --english programs only; check width and rounds")
    if args.save and (not verified or args.save.exists()):
        p.error("saving requires tests and an unused private path")
    program(args)
