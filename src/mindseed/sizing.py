# SPDX-License-Identifier: Apache-2.0
"""Feasibility estimates, never a guarantee of measured speed or a rental request."""
import math
import os
import subprocess
import sys

# name, total M, active M, aggregate KV width per layer, layers, implemented
# Larger candidates are design envelopes, not imported architectures or weights.
SHAPES = (
    ("ms-50m", 49.297408, 49.297408, 512, 12, True),
    ("ms-100m", 99.307776, 99.307776, 768, 12, True),
    ("ms-124m", 124.276992, 124.276992, 768, 12, True),
    ("ms-500m", 501.738496, 501.738496, 1280, 22, True),
    ("1b", 1000, 1000, 512, 24, False),
    ("3b-a750m", 3000, 750, 512, 28, False),
    ("8b-a1b", 8000, 1000, 512, 32, False),
    ("8b", 8000, 8000, 1024, 32, False),
    ("16b-a2b", 16000, 2000, 512, 40, False),
    ("16b", 16000, 16000, 1024, 40, False),
    ("30b-a3b", 30000, 3000, 512, 48, False),
    ("30b", 30000, 30000, 1024, 48, False),
)


def physical_gib():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) / 2**30
    if os.name == "posix" and "SC_PHYS_PAGES" in os.sysconf_names:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    raise ValueError("supply --ram-gib for this platform")


def estimate(ram, available=None, *, tokens=10**9, seconds=300, overhead=0, bits=4,
             bandwidth=None, min_tps=15, context=1024, sustained_pf=None, hourly_usd=None):
    values = (ram, tokens, seconds, min_tps, context, available, bandwidth, sustained_pf, hourly_usd)
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in values):
        raise ValueError("capacities, tokens and rates must be finite and positive")
    if not 0 <= overhead < seconds or bits not in (4, 8):
        raise ValueError("invalid overhead or quantization")
    if available is not None and available > ram:
        raise ValueError("available memory exceeds installed memory")
    # Leave space for the OS, other applications and bursts in memory use.
    usable = max(0, ram - max(3, 0.30 * ram))
    if available is not None:
        usable = min(usable, available * 0.8)
    bytes_per_weight = 0.65 if bits == 4 else 1.12
    required = tokens / (seconds - overhead)
    results = []
    for name, total, active, kv_width, layers, implemented in SHAPES:
        # FP16 K and V, batch one; reserve a further GiB for runtime/scratch.
        kv = 4 * context * kv_width * layers
        resident = 1 + (total * 1e6 * bytes_per_weight + kv) / 2**30
        rate = None
        if bandwidth is not None:
            rate = bandwidth * 1e9 / (active * 1e6 * bytes_per_weight + kv)
        pf = 6 * active * 1e6 * required / 1e15
        elapsed = None if sustained_pf is None else 6 * active * tokens / 1e9 / sustained_pf + overhead
        price = None if elapsed is None or hourly_usd is None else elapsed * hourly_usd / 3600
        results.append({
            "name": name, "total_m": total, "active_m": active, "trainer": implemented,
            "inference_gib": round(resident, 2), "fits": resident <= usable,
            "bandwidth_ceiling_tps": round(rate, 1) if rate is not None else None,
            "decode_not_ruled_out": rate >= min_tps if rate is not None else None,
            "required_training_pflops": round(pf, 3),
            "projected_seconds": round(elapsed, 2) if elapsed is not None else None,
            "projected_compute_usd": round(price, 4) if price is not None else None,
            "compute_not_ruled_out": pf <= sustained_pf if sustained_pf is not None else None,
        })
    def eligible(row):
        return (row["fits"] and row["decode_not_ruled_out"] is not False
                and row["compute_not_ruled_out"] is not False)
    candidates = [r for r in results if eligible(r)]
    # No automatic promotion to a research-only trainer.
    supported = [r for r in candidates if r["trainer"] and context <= 1024]
    return {"ram_gib": ram, "model_budget_gib": round(usable, 2), "bits": bits,
            "tokens": tokens, "training_seconds": seconds - overhead,
            "required_tokens_s": math.ceil(required),
            "largest_dense_candidate": next((r["name"] for r in reversed(candidates)
                                             if r["total_m"] == r["active_m"]), None),
            "largest_sparse_candidate": next((r["name"] for r in reversed(candidates)
                                              if r["total_m"] != r["active_m"]), None),
            "implemented_candidates": [r["name"] for r in supported],
            "estimates_only": True, "profiles": results}
