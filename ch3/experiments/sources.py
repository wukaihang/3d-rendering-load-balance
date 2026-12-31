"""Verify the chapter-specific source snapshots against the original member lists.

The acquisition scripts captured all files in src/reset, including unrelated
experiments. The measured envelopes stay unchanged. A distribution archive is
a different file with a different name. Its included contents must still match
the individual hashes recorded at measurement time.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R


import csv
import hashlib
import io
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = R("experiments/source_index.csv")
CHECKPOINT = "a4af400a786ab03f75e89a5db381056f314df42c"
ORIGINAL = "sources.tar.gz"
PUBLISHED = "sources.ch3.tar.gz"
EXCLUDE = frozenset(
    f"src/reset/{name}"
    for name in "joint.py models.py policy.py replay.py report.py service.cu tile.py".split()
)
NESTED = "results/major/equality/sources.tar.gz"
EQUALITY = R("results/baselines/major/equality")


def require(condition, label):
    if not condition:
        raise ValueError(f"Snapshot mismatch: {label}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def members(payload):
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for entry in tar:
            path = Path(entry.name)
            require(
                entry.isfile()
                and entry.name == path.as_posix()
                and not path.is_absolute()
                and ".." not in path.parts
                and entry.name not in files,
                entry.name,
            )
            files[entry.name] = tar.extractfile(entry).read()
    return files


def index():
    require(
        digest(INDEX.read_bytes())
        == "a9bb1147921f1313dfdceb27bdb0ff6173b886cfe957cc7fe8a98bb72529fe28",
        INDEX,
    )
    with INDEX.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {row["folder"]: row for row in rows}
    require(len(data) == len(rows) == 29, INDEX)
    return data


def receipt(folder):
    return index()[folder.resolve().relative_to(ROOT).as_posix()]


def read_sources(folder, sealed_digest):
    """Check both the receipt and every retained member, with one nested snapshot."""
    record = receipt(folder)
    require(record["original_sha256"] == sealed_digest, folder)
    payload = (folder / PUBLISHED).read_bytes()
    require(digest(payload) == record["published_sha256"], folder)
    manifest = (folder / "sources.sha256").read_bytes()
    require(digest(manifest) == record["members_sha256"], folder)
    expected = {}
    for row in manifest.decode().splitlines():
        checksum, name = row.split(maxsplit=1)
        require(name not in expected, name)
        expected[name] = checksum
    actual = members(payload)
    require(actual.keys() == expected.keys() - EXCLUDE, folder)
    require(len(actual) == int(record["included"]), folder)
    require(len(expected.keys() & EXCLUDE) == int(record["excluded"]), folder)
    for name, content in actual.items():
        if name == NESTED:
            read_sources(EQUALITY, expected[name])
            require(content == (EQUALITY / PUBLISHED).read_bytes(), name)
        else:
            require(digest(content) == expected[name], (folder, name))
    return actual


def prepare_nested(contents):
    """In a fresh rerun directory the inner launcher checks its own reduced inputs."""
    if NESTED in contents:
        name = "results/major/equality/sources.sha256"
        contents[name] = b"".join(
            row
            for row in contents[name].splitlines(keepends=True)
            if row.decode().split(maxsplit=1)[1].strip() not in EXCLUDE
        )


def verify_records():
    """Compare every retained measurement against its pre-move Git object."""
    folders = {
        "results/cag2": "results/validation",
        "results/coord": "results/baselines/coord",
        "results/revision": "results/baselines/revision",
        "results/major": "results/baselines/major",
    }
    relocated = {record["git_path"] for record in index().values()}
    # Documentation and the generated batch index have new relative paths.
    relocated.update(
        (
            "results/major/manifest.csv",
            "results/major/README.md",
            "results/revision/README.md",
        )
    )
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", CHECKPOINT, "--", *folders], cwd=ROOT
    )
    expected = {}
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.decode().split("\t", 1)
        if raw in relocated:
            continue
        prefix, name = raw.rsplit("/", 1)
        root = "/".join(prefix.split("/")[:2])
        target = Path(folders[root]) / Path(raw).relative_to(root)
        require("\n" not in name, raw)
        expected[target] = meta.split()[2]
    require(len(expected) == 6053, "record count")
    calculated = subprocess.check_output(
        ["git", "hash-object", "--no-filters", "--stdin-paths"],
        input="".join(f"{p}\n" for p in expected),
        text=True,
        cwd=ROOT,
    )
    for path, oid in zip(expected, calculated.splitlines(), strict=True):
        require(oid == expected[path], path)
    print(f"{len(expected)} original records match the Git checkpoint byte for byte.")


def verify_history():
    """Optional independent audit, using only local Git blobs and no extraction."""
    for folder, row in index().items():
        key = f"{CHECKPOINT}:{row['git_path']}"
        original = subprocess.check_output(["git", "cat-file", "blob", key], cwd=ROOT)
        require(digest(original) == row["original_sha256"], key)
        before = members(original)
        published = read_sources(ROOT / folder, digest(original))
        require(before.keys() - EXCLUDE == published.keys(), key)
        for name, data in published.items():
            if name == NESTED:
                require(
                    digest(before[name]) == receipt(EQUALITY)["original_sha256"], name
                )
                require(data == (EQUALITY / PUBLISHED).read_bytes(), name)
            else:
                require(data == before[name], (key, name))
    print("All 29 source packages compared with original Git blobs.")
    verify_records()


if __name__ == "__main__":
    verify_history()
