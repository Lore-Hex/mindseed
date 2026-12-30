# SPDX-License-Identifier: Apache-2.0
"""Check two public MS-100M checkpoints. Never accept this in the private slot protocol."""

import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_8gpu as gpu

from mindseed import local, pack

PARAMETERS = 99_307_776
PROFILE = "ms-100m"


def unpack(data, recipe=gpu.CORRECTIONS):
    header, blob = data.split(b"\n", 1)
    if len(header) > 16384:
        raise ValueError("oversized receipt")
    info = json.loads(header)
    if recipe not in gpu.WIDE_RECIPES:
        raise ValueError("unknown public MS-100M recipe")
    name = recipe
    n = info["q8_bytes"]
    if not (
        isinstance(n, int)
        and PARAMETERS < n < 120 * 1024**2
        and len(blob) == 2 * n
        and info["profile"] == PROFILE
        and info["root"] == gpu.public_root(name)
        and info["parameters"] == PARAMETERS
        and info["targets"] == 2 * gpu.BUDGET
        and info["midpoint_targets"] == gpu.BUDGET
        and 0 < info["midpoint_seconds"] < info["train_seconds"] < 900
        and info["rank_cache"] is True
        and info["kernel_sha256"] == gpu.WIDE_KERNELS
        and info["recipe"] == name
        and (
            name not in gpu.WEIGHTED_WSP
            or (info.get("flat_clip") is True and info.get("answer_weight") == 32)
        )
        and (name != gpu.RESTARTS or info["train_seconds"] < gpu.WSP100_TRAIN_LIMIT_S)
        and info["confidential"] is False
        and info["attested"] is False
        and (info["blocks"], info["ffn_width"]) == (12, 2112)
        and info["scaled_norms"] is False
        and math.isclose(info["last_lr"], gpu.trial_rate(2 * gpu.STEPS - 1, name))
        and info["qk_relative_errors"]
        and all(math.isfinite(v) and 0 <= v < 0.03 for v in info["qk_relative_errors"].values())
        and info["after"]
        and all(math.isfinite(v) for v in info["after"].values())
        and info["midpoint_sha256"] != info["sha256"]
    ):
        raise ValueError("wrong public MS-100M run")
    models = (blob[n:], blob[:n])
    for model, field in zip(models, ("midpoint_sha256", "sha256"), strict=True):
        if not model.startswith(b"GGUF") or hashlib.sha256(model).hexdigest() != info[field]:
            raise ValueError(f"invalid {field}")
    return info, models


def save(data, revision, recipe=gpu.CORRECTIONS):
    info, models = unpack(data, recipe)
    cache = local.cache_dir()
    builds = []
    for i, model in enumerate(models, 1):
        sha = hashlib.sha256(model).hexdigest()
        plan = {
            "recipe": "public-ablation-v1:" + recipe,
            "profile": PROFILE,
            "root": info["root"],
            "confidential": False,
            "attested": False,
            "seed": 42,
            "tokens": i * gpu.BUDGET,
            "schedule_targets": 2 * gpu.BUDGET,
            "quant": "Q8_0",
            "parameters": PARAMETERS,
            "gpu": "8xB300",
            "revision": revision,
            "artifact": sha,
        }
        ident = local.key(plan)
        path = cache / (ident + ".gguf")
        if path.exists() or path.with_suffix(".json").exists():
            raise ValueError("checkpoint already present")
        pack.atomic(path, model)
        receipt = {"plan": plan, "sha256": sha, "run": info}
        pack.atomic(path.with_suffix(".json"), pack.canonical(receipt))
        if local.cached(cache, ident) != path:
            raise ValueError("cache verification failed")
        builds.append(ident)
    info["midpoint_build_id"], info["build_id"] = builds
    return info, cache / (builds[-1] + ".gguf")
