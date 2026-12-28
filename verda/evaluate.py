# SPDX-License-Identifier: Apache-2.0
"""Small matched greedy-completion probes, not a general reasoning benchmark."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "verda")]
import session

from mindseed import local, mix, pack

PROBES = (
    ("fact", "The capital city of France is", r"Paris\b"),
    ("fact", "Water freezes at a temperature of zero degrees", r"Celsius\b"),
    ("fact", "The largest planet in our solar system is", r"Jupiter\b"),
    ("fact", "The chemical symbol for oxygen is", r"O\b"),
    ("arithmetic", "2 + 3 =", r"5(?![\d.]\d)\b"),
    ("arithmetic", "12 - 5 =", r"7(?![\d.]\d)\b"),
    ("arithmetic", "Twice six is", r"(?:12|twelve)\b"),
    ("arithmetic", "1, 2, 3, 4, 5, 6,", r"7\b"),
    ("code", "def add(a, b):\n    return", r"(?:a\s*\+\s*b|b\s*\+\s*a)\s*$"),
    ("code", "def square(x):\n    return", r"x\s*(?:\*\s*x|\*\*\s*2)\s*$"),
    ("code", "def size(items):\n    return", r"len\(items\)\s*$"),
    ("code", "def first(items):\n    return", r"items\[0\]\s*$"),
)


def score(answer, pattern):
    value = answer.strip()
    tokens = re.findall(r"\w+|[^\s\w]", value.lower())
    loop = len(tokens) >= 6 and len(set(tokens[:6])) == 1
    match = bool(value and not loop and re.match(pattern, value.splitlines()[0], re.IGNORECASE))
    return {"text": answer, "prefix_hit": match, "blank_or_repeat": not value or loop}


def evaluate(folder, runtime, profile):
    model = folder / (profile + ".gguf")
    raw = pack.limited(folder / (profile + ".json"), 65536)
    info, _ = session.result(raw + b"\n" + pack.limited(model, session.MAX_MODEL),
                             profile, mix.MS50_ROOT)
    cases = []
    for group, prefix, pattern in PROBES:
        started = time.monotonic()
        p = subprocess.run(
            [runtime, "--offline", "--device", "none", "--gpu-layers", "0", "--no-conversation",
             "--no-escape", "--no-warmup", "--no-display-prompt", "--simple-io", "--verbosity",
             "1", "-t", "2", "--temp", "0", "-m", model, "-n", "24", "-f", "/dev/stdin"],
            input=prefix.encode(), capture_output=True, check=True, timeout=45,
            env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
        cases.append({"category": group, "prefix": prefix,
                      "seconds_with_load": time.monotonic()-started,
                      **score(p.stdout.decode(errors="replace"), pattern)})
    return {"profile": profile, "sha256": info["sha256"],
            "heldout_perplexity_at_init": {k: math.exp(v) for k, v in info["before"].items()},
            "heldout_perplexity_before_export": {k: math.exp(v) for k, v in info["after"].items()},
            "hits_by_category": {group: sum(c["prefix_hit"] for c in cases if c["category"] == group)
                                 for group in sorted({c["category"] for c in cases})},
            "prefix_hits": sum(c["prefix_hit"] for c in cases),
            "blank_or_repeat": sum(c["blank_or_repeat"] for c in cases), "cases": cases}


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--llama-dir", type=Path, required=True)
    args = parser.parse_args()
    binary = local.runtime(args.llama_dir, "llama-completion")
    for name in session.PROFILES:
        print(json.dumps(evaluate(args.folder, binary, name), allow_nan=False))
