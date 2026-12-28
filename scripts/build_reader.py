# SPDX-License-Identifier: Apache-2.0
"""Build a source-only reader drive. No network, runtime, weights or private inputs."""
import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mindseed import cli, local, pack

STATIONS = ("Birch", "Cedar", "Maple", "Pine", "Ash", "Willow", "Elm", "Oak")
COLORS = ("red", "blue", "green", "yellow", "black", "white", "orange", "purple")
GUIDES = ("field-notes.txt", "almanac.txt", "workshop.txt")


def station(name, color):
    return f"The signal at {name} is {color}."


def lessons():
    # Hold out two colors at every station. The same model must read either edition.
    for shift in (3, 6, 2, 5, 7, 4):
        for i, name in enumerate(STATIONS):
            color = COLORS[(i + shift) % len(COLORS)]
            yield (f"{station(name, color)}\nQuestion: What is the signal at {name}?\n"
                   f"Answer: {color}.\n")


def register(edition):
    return "".join(station(name, COLORS[(i + edition) % len(COLORS)]) + "\n"
                   for i, name in enumerate(STATIONS))


def build(dest, edition=0):
    with tempfile.TemporaryDirectory() as tmp:
        training = Path(tmp) / "training"
        library = Path(tmp) / "library"
        training.mkdir()
        library.mkdir()
        for name in ("signals.txt", "signals.py"):
            shutil.copyfile(ROOT / "examples/base" / name, training / name)
        pack.atomic(training / "reading.txt", "".join(lessons()).encode())
        for name in GUIDES:
            shutil.copyfile(ROOT / "examples/references" / name, library / name)
        pack.atomic(library / "stations.txt", register(edition).encode())
        args = cli.parser().parse_args([
            "pack", str(training), str(dest), "--source", "mindseed-reader-v1",
            "--license", "Apache-2.0", "--usb", "--references", str(library),
            "--reference-source", "mindseed-field-guide-v1", "--reference-license", "Apache-2.0",
        ])
        result = cli.execute(args)
    cli.verify_usb(dest, result["root"], result["source_checksums_sha256"])
    return result


def archive(folder, output):
    # Fixed order, date, modes and paths. Dataset chunks already use zstd.
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED) as out:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo("Mindseed/" + path.relative_to(folder).as_posix())
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                out.writestr(info, path.read_bytes())
    return local.file_hash(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .zip file")
    parser.add_argument("--edition", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        drive = Path(tmp) / "drive"
        pins = build(drive, args.edition)
        pins["archive_sha256"] = archive(drive, args.output)
        print(json.dumps(pins, indent=2))
