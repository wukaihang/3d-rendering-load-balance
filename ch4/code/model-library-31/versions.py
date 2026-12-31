"""Identify the original drivers used by the 62-session measurements."""

import gzip
import hashlib

from experiment import HERE, ROOT, check, digest, read

ARCHIVE = HERE / "实测" / "20261231"


def original_digest(path):
    original = gzip.decompress((ARCHIVE / (path.name + ".gz")).read_bytes())
    return hashlib.sha256(original).hexdigest()


def verify_drivers(recorded, current):
    if recorded == current:
        return
    # The 31-session scheduler has its own check and is not used by the
    # 62-session worker. Accept only the documented pair of driver versions.
    previous = current.copy()
    for row in read(ARCHIVE / "versions.csv"):
        path = HERE / row["name"]
        check(path.name in ("experiment.py", "rolling.py"), "unknown driver")
        key = str(path.relative_to(ROOT))
        check(current[key] == row["current"], f"changed driver: {key}")
        previous[key] = original_digest(path)
        check(previous[key] == row["measured"], f"changed archive: {key}")
    check(recorded == previous, "changed measurement code or input")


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
