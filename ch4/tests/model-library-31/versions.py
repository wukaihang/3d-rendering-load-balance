"""Identify the original drivers used by the 62-session measurements."""

import gzip
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "model-library-31"))

from experiment import HERE, ROOT, check, digest, read

RESULTS = ROOT / "ch4/results/model-library-31"
ARCHIVE = RESULTS / "20261231"
PAIRED = RESULTS / "20270101"


def original_digest(path, folder=ARCHIVE):
    original = gzip.decompress((folder / (path.name + ".gz")).read_bytes())
    return hashlib.sha256(original).hexdigest()


def verify_drivers(recorded, current):
    if recorded == current:
        return
    # Undo one complete revision at a time. Never mix individual files from
    # different runs or exempt the shared renderer and input files.
    previous = current.copy()
    for folder, names in (
        (PAIRED, ["rolling.cu", "rolling.py"]),
        (ARCHIVE, ["experiment.py", "rolling.py"]),
    ):
        rows = read(folder / "versions.csv")
        check([r["name"] for r in rows] == names, "unexpected driver revision")
        for row in rows:
            path = HERE / row["name"]
            key = str(path.relative_to(ROOT))
            check(previous[key] == row["current"], f"changed driver: {key}")
            previous[key] = original_digest(path, folder)
            check(previous[key] == row["measured"], f"changed archive: {key}")
        if recorded == previous:
            return
    raise ValueError("changed measurement code or input")


def matches_baseline(path, environment):
    if f"{digest(path)}  {path.name}" in environment:
        return True
    if path != HERE / "experiment.py":
        return False
    return any(
        r["name"] == path.name
        and r["current"] == digest(path)
        and r["measured"] == original_digest(path)
        and f"{r['measured']}  {path.name}" in environment
        for r in read(ARCHIVE / "versions.csv")
    )
