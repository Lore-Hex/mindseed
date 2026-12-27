# SPDX-License-Identifier: Apache-2.0
"""Source-only launcher. Use python3 -I -B mindseed.py ..."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mindseed.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
