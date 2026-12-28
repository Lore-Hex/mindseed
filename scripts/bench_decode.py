# SPDX-License-Identifier: Apache-2.0
"""Compare MS-50M decoders offline, including CLI startup and cache verification."""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "verda")]
import evaluate

from mindseed import local

PROSE = (
    "When the moon passes between the Earth and the Sun,",
    "The two main ingredients in bread are",
    "To find the area of a triangle,",
    "One reason for keeping a journal is",
    "The first step in growing tomatoes is",
    "There are several ways to reduce waste in a city.",
    "A magnet attracts",
    "In the middle of the night, the door opened and",
    "A dictionary in Python is",
    "A scientist collected samples from three different lakes.",
    "In winter, the days are shorter because",
    "If you look closely at the surface of a leaf,",
)


def repetitions(text):
    words = re.findall(r"\w+|[^\s\w]", text.casefold())
    grams = list(zip(words, words[1:], words[2:], words[3:]))
    return len(grams) - len(set(grams)), len(grams)


def compare(build_id):
    cache = local.cache_dir()
    build = local.checked_build(cache, local.resolve_id(cache, build_id))
    if not build or build[1].get("profile") != "ms-50m":
        raise ValueError("expected a cached MS-50M build")
    runs = {"greedy": [], "default": []}
    probes = [(text, pattern) for _, text, pattern in evaluate.PROBES]
    for i, (prompt, pattern) in enumerate(probes + [(text, None) for text in PROSE]):
        # Alternate order to share filesystem warmup and changes in CPU load.
        for mode in (runs if i % 2 else reversed(runs)):
            cmd = [sys.executable, "-I", "-B", ROOT / "mindseed.py", "run", build_id,
                   "--prompt", prompt, "--tokens", "24" if pattern else "64"]
            if mode == "greedy":
                cmd.extend(["--decode", "greedy"])
            started = time.perf_counter()
            raw = subprocess.check_output(cmd, timeout=30)
            ms = (time.perf_counter() - started) * 1000
            answer = raw.decode(errors="replace")
            if not answer.strip():
                raise ValueError(f"empty completion: {mode} probe {i}")
            runs[mode].append((ms, answer))

    summary = {}
    for mode, rows in runs.items():
        short, prose = rows[:len(probes)], rows[len(probes):]
        hits = sum(evaluate.score(answer, pattern)["prefix_hit"]
                   for (_, answer), (_, pattern) in zip(short, probes, strict=True))
        repeated, total = map(sum, zip(*(repetitions(s) for _, s in prose)))
        if not total:
            raise ValueError("not enough prose to measure repetition")
        summary[mode] = {
            "prefix_hits": hits, "prefix_probes": len(short), "prose_probes": len(prose),
            "median_24_ms": round(statistics.median(ms for ms, _ in short), 1),
            "median_64_ms": round(statistics.median(ms for ms, _ in prose), 1),
            "repeated_4grams": repeated, "total_4grams": total,
            "repeat_fraction": round(repeated / total, 4),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_id", help="cached MS-50M ID; set MINDSEED_LLAMA_DIR")
    print(json.dumps(compare(parser.parse_args().build_id), indent=2))
