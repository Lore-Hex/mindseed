# SPDX-License-Identifier: Apache-2.0
"""Also runs under python -I -S -B without pytest, installed packages or CUDA."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PocketTest(unittest.TestCase):
    def test_source_only_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            python = [sys.executable, "-I", "-B", "-S"]
            pins = []
            for name in ("first.zip", "second.zip"):
                archive = work / name
                cmd = [*python, ROOT / "scripts/build_portable.py", archive]
                pins.append(json.loads(subprocess.check_output(cmd, cwd=work)))
            self.assertEqual(pins[0], pins[1])
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {"Mindseed/"+s for s in (
                    "LICENSE", "NOTICE", "reader.py", "train.c", "README.md", "books.json",
                    "signals.txt", "workshop.txt", "almanac.txt", "field-notes.txt")})
                z.extractall(work)
            drive = work / "Mindseed"
            reader = [*python, drive / "reader.py", pins[0]["books_sha256"]]
            data = subprocess.check_output(reader, cwd=work)
            self.assertEqual(data, (drive / "signals.txt").read_bytes())
            result = json.loads(subprocess.check_output([*reader, "what is solar noon"], cwd=work))
            hit, = result["excerpts"]
            book = (drive / "almanac.txt").read_bytes()
            self.assertEqual(hit["text"].encode(), book[hit["start"]:hit["end"]])
            self.assertIn("meridian", hit["text"])
            (drive / "almanac.txt").write_bytes(b"replacement")
            failed = subprocess.run(reader, cwd=work, capture_output=True, check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(failed.stdout)
            exe = work / ("train.exe" if os.name == "nt" else "train")
            cmd = [os.getenv("CC", "clang" if os.name == "nt" else "cc"),
                   "-O2", "-std=c99", drive / "train.c", "-o", exe]
            if os.name != "nt":
                cmd.append("-lm")
            subprocess.run(cmd, cwd=work, check=True)
            before = set(work.rglob("*"))
            command = [exe, "The signal word at Copper Cove is "]
            run = subprocess.run(command, input=data, capture_output=True, check=True, cwd=work)
            losses = [float(line.split()[-1]) for line in run.stderr.splitlines()]
            self.assertLess(losses[1], losses[0])
            self.assertTrue(run.stdout.strip())
            self.assertEqual(before, set(work.rglob("*")))
            for invalid in (b"", b"x"*65537):
                res = subprocess.run(command, input=invalid, capture_output=True, cwd=work, check=False)
                self.assertNotEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
