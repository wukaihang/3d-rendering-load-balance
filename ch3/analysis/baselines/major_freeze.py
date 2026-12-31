"""Verify the two historical checklists without touching live sources."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import csv
import hashlib
from zipfile import ZipFile

ROOT = Path(R("results/baselines/major/history"))
BATCH = {
    "revision": Path(R("results/baselines/revision")),
    "parallel": Path(R("results/baselines/revision/parallel")),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def members(folder):
    for line in (folder / "sources.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if not Path(name).is_absolute():
            yield name, digest


def verify():
    legacy = (ROOT / "legacy_files.sha256").read_text().splitlines()
    assert len(legacy) == 95 and len(set(legacy)) == 95
    for row in legacy:
        value, name = row.split(maxsplit=1)
        assert (
            sha(
                (
                    R("results/baselines") / Path(name).relative_to("results")
                ).read_bytes()
            )
            == value
        ), name
    print("95 archived record files verified")
    with (ROOT / "snapshot.csv").open() as f:
        manifest = list(csv.DictReader(f))
    for batch, folder in BATCH.items():
        historical = dict(members(folder))
        recorded = {r["path"]: r["sha256"] for r in manifest if r["batch"] == batch}
        assert len(historical) == 10 and historical.items() <= recorded.items()
        with ZipFile(ROOT / (batch + ".zip")) as z:
            assert set(z.namelist()) == set(recorded)
            for path, digest in recorded.items():
                assert sha(z.read(path)) == digest, path
        print(
            batch,
            "checklist",
            len(historical),
            "additional",
            len(recorded) - len(historical),
            "verified",
        )


if __name__ == "__main__":
    verify()
