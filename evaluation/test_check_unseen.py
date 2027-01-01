# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_unseen import index, scan


def test_every_alignment_and_changed_premise():
    text = np.arange(56, 88, dtype="<u2")
    filters = index({"match": text})
    for start in range(33):
        a = np.zeros((1, 64), dtype="<u2")
        a[0, start : start + 32] = text
        assert scan(a, filters) == {"match"}
        a[0, start + 20] = 59
        assert not scan(a, filters)
    broken = np.zeros((2, 64), dtype="<u2")
    broken[0, -16:] = text[:16]
    broken[1, :16] = text[16:]
    assert not scan(broken, filters)
