# SPDX-License-Identifier: Apache-2.0
"""Read-only CC capacity comparison. No workload, cloud mutation or reservation API."""
import argparse
import json
import math
import os
import sys
import urllib.request as http
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mindseed import sizing

# Dense BF16 tensor-core peaks, PFLOP/s per eight-GPU SXM node. See docs/sizing.md.
PEAK = {"B200": 18, "B300": 18, "H100": 7.912, "H200": 7.912}


class DirectOnly(http.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("unexpected provider redirect")


def request(url, headers, data=None):
    client = http.build_opener(http.ProxyHandler({}), DirectOnly())
    req = http.Request(url, headers=headers, data=data)
    with client.open(req, timeout=15) as response:
        return json.loads(response.read(4 * 1024 * 1024))


def verda(types, availability):
    locations = {x["location_code"]: x["availabilities"] for x in availability}
    for row in types:
        name = row["instance_type"]
        if name not in {f"8{gpu}.240V.CC.{cpu}" for gpu in ("B200", "B300")
                        for cpu in ("AMD", "INTEL")}:
            continue
        if row["currency"].lower() != "usd":
            raise ValueError("expected USD")
        for price in row["location_prices"]:
            code = price["location_code"]
            if price.get("spot_price") is not None:
                yield {"provider": "Verda", "sku": name, "region": code, "gpu": name[1:5],
                       "stock": name in locations.get(code, []), "billing": "spot",
                       "usd_hour": float(price["spot_price"])}


def voltage(tiers):
    for row in tiers["tiers"]:
        if (row["kind"] == "gpu" and row["gpuCount"] == 8 and row["gpuType"] in PEAK
                and row["tee"] in ("Intel TDX", "AMD SEV-SNP")):
            yield {"provider": "VoltageGPU", "sku": row["resourceName"], "gpu": row["gpuType"],
                   "stock": row["available"] > 0, "billing": "hour upfront, unused time refunded",
                   "vendor_gpu_evidence": row["gpuAttestation"] is True,
                   "usd_hour": float(row["pricePerHour"])}


def confidential(sizes, limits, *, single_images=None):
    """Quoted price per whole Spot VM, not per GPU. Stock is regional, quota is not."""
    org = limits["org"]
    count = 1 if single_images is not None else 8
    supported = {sku for image in (single_images or {}).get("items", [])
                 if image["family"] == "confos-gpu" and image["status"] == "active"
                 for artifact in image["artifacts"] if artifact["tee"] == "tdx"
                 and artifact.get("referenceManifest", {}).get("digest")
                 for sku in artifact["sizes"]}
    for row in sizes["items"]:
        gpu = row.get("gpu") or {}
        if (gpu.get("count") != count or gpu["model"].upper() not in PEAK
                or "spot" not in row["purchaseOptions"] or "tdx" not in row["tees"]):
            continue
        if count == 1 and (gpu["model"].upper() != "B300" or row["id"] not in supported):
            continue
        price = row.get("spotPrice")
        if not price:
            continue
        if price["currency"] != "USD":
            raise ValueError("expected USD")
        needs = {"instances": 1, "spotGpus": gpu["count"], "vcpus": row["vcpus"]}
        shortage = {k: n + org[k]["inUse"] - org[k]["limit"] for k, n in needs.items()}
        for location in row["locations"]:
            if "tdx" not in location["tees"]:
                continue
            yield {"provider": "Confidential Cloud", "sku": row["id"], "region": location["id"],
                   "gpu_count": count,
                   "gpu": gpu["model"].upper(), "tee": "tdx", "billing": "spot",
                   "usd_hour": float(price["perHour"]), "stock": location["spotAvailable"] is True,
                   "org_shortfall": {k: n for k, n in shortage.items() if n > 0}}


def fetch(provider, *, single_b300=False):
    if single_b300 and provider != "confidential":
        raise ValueError("single B300 catalog check requires Confidential Cloud")
    if provider == "confidential":
        base = "https://api.cloud.confidential.ai/v1/"
        headers = {"Authorization": "Bearer " + os.environ["CONFIDENTIAL_AI_CLOUD_API_KEY"],
                   "Api-Version": "2026-10-15", "Accept": "application/json"}
        images = request(base + "images", headers) if single_b300 else None
        return confidential(request(base + "sizes", headers), request(base + "limits", headers),
                            single_images=images)
    if provider == "voltage":
        return voltage(request("https://api.voltagegpu.com/api/confidential/vm/tiers",
                               {"X-API-Key": os.environ["VOLT_API_KEY"]}))
    base = "https://api.verda.com/v1/"
    auth = request(base + "oauth2/token", {"Content-Type": "application/json"}, json.dumps({
        "grant_type": "client_credentials", "client_id": os.environ["VERDA_CLOUD_API_ID"],
        "client_secret": os.environ["VERDA_CLOUD_API_SECRET"]}).encode())
    headers = {"Authorization": "Bearer " + auth["access_token"]}
    return verda(request(base + "instance-types", headers),
                 request(base + "instance-availability?is_spot=true", headers))


def scenario(offer, profile, tokens, mfu, overhead):
    rate = offer["usd_hour"]
    if not (0 < mfu <= 1 and 0 <= overhead < 300 and 0 < rate < math.inf):
        raise ValueError("invalid utilization, overhead or rate")
    peak = PEAK[offer["gpu"]] * offer.get("gpu_count", 8) / 8
    estimates = sizing.estimate(32, tokens=tokens, overhead=overhead, sustained_pf=peak * mfu,
                                hourly_usd=rate)
    row = next(x for x in estimates["profiles"] if x["name"] == profile)
    return {**offer, "dense_bf16_peak_pf": peak,
            "five_min_required_mfu": round(row["required_training_pflops"] / peak, 4),
            "estimated_seconds": row["projected_seconds"], "estimated_usd": row["projected_compute_usd"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("provider", choices=("voltage", "verda", "confidential"))
    p.add_argument("--single-b300", action="store_true",
                   help="Confidential Cloud: quote only 1x B300 with an active TDX ConfOS image")
    p.add_argument("--profile", choices=("ms-50m", "ms-100m", "ms-500m"), default="ms-500m")
    p.add_argument("--tokens", type=int)
    p.add_argument("--mfu", type=float, default=0.35, help="assumed fraction of dense peak")
    p.add_argument("--overhead", type=float, default=0, help="assumed billed nontraining seconds")
    args = p.parse_args()
    n = args.tokens if args.tokens is not None else (4_000_000_000 if args.profile == "ms-500m"
                                                    else 1_000_000_000)
    if args.single_b300 and args.provider != "confidential":
        p.error("--single-b300 requires confidential")
    rows = [scenario(x, args.profile, n, args.mfu, args.overhead)
            for x in fetch(args.provider, single_b300=args.single_b300)]
    print(json.dumps({"as_of": datetime.now(UTC).isoformat(), "profile": args.profile,
                      "targets": n, "assumed_mfu": args.mfu, "overhead_seconds": args.overhead,
                      "attestation_verified": False, "reservation": False,
                      "in_stock_with_org_quota": sum(x["stock"] and not x.get("org_shortfall") for x in rows),
                      "offers": sorted(rows, key=lambda r: (not r["stock"], r["estimated_usd"]))},
                     indent=2))


if __name__ == "__main__":
    main()
