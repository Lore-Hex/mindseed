# SPDX-License-Identifier: Apache-2.0
"""Write a serial circuit from English, then test/repair with visible examples."""

import argparse
import itertools
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


@torch.no_grad()
def program(args):
    from safetensors.torch import save

    lines = [s.strip() for s in args.spec.read_text().splitlines() if s.strip()]
    if len(lines) != 8:
        raise ValueError("expected one sentence for each of eight conditions")
    cases = check_file(args.checks) if args.checks else None
    base, _ = im.m.load_core(args.build, args.tokenizer, args.device)
    reader, varied = rev.load_language(base.core, args.english, args.build, args.device)
    tokens = spec.encode(
        base.core, spec.tokenizer(args.tokenizer), lines, args.device, lexical=varied
    )
    weights = reader(tokens[None]).cpu()
    if cases is not None:
        repair = rev.load_repair(base.core, args.repair, args.build, args.device)
        rng = torch.Generator().manual_seed(550924)
        for step in range(args.rounds + 1):
            candidate = rev.hard(weights)
            prefix, depth, y = rev.feedback(candidate, cases)
            if not depth.item():
                print(f"All 84 visible prefixes match. Revisions: {step}.")
                break
            if step == args.rounds:
                raise SystemExit("Verification failed. No output circuit saved or executed.")
            obs = rev.evidence(candidate, prefix, depth, y)
            noise = rev.jitter(1, step, rng)
            weights = repair(obs.to(args.device), noise.to(args.device)).cpu()
    else:
        print("Unverified draft. No examples supplied.")
    rev.hard(weights)
    # Execution uses just the final 98 scalars, not the reference or writer.
    data = torch.tensor(
        [[[[v // 2, v % 2] for v in symbols(args.left, args.right)]]], dtype=torch.float
    )
    out = im.m.execute(weights, data, hard=True)[0, 0].int().tolist()
    print("Output:", "".join(map(str, out[::-1])))
    if args.save:
        with args.save.open("xb") as f:
            f.write(save({"weights": weights.contiguous()}))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", required=True)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--english", required=True, type=Path)
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--repair", type=Path)
    p.add_argument("--checks", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if bool(args.repair) != bool(args.checks) or not 0 <= args.rounds <= 16:
        p.error("use --checks and --repair together and 0-16 revisions")
    if args.save and (not args.checks or args.save.exists()):
        p.error("saving requires tests and an unused private path")
    program(args)
