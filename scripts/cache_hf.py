# SPDX-License-Identifier: Apache-2.0
"""Resolve a public pack on the cache host. No user URLs, files or credentials."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cache_smol

from mindseed import hf_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--shards", type=Path, help="operator cache for source Parquet files")
    args = parser.parse_args()
    try:
        roots = json.loads((REPO / "data/mix.json").read_bytes())["roots"]
        name = next((k for k, v in roots.items() if v == args.root), None)
        if name is not None:
            result = cache_smol.ensure(name, args.store, args.shards or args.store / "upstream",
                                       args.root, offline=args.offline)
        else:
            result = hf_cache.ensure(args.root, args.store, REPO / "catalog.json",
                                     offline=args.offline)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
