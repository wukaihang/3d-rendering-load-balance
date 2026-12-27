"""Reconstruct the two historical checklists and verify without touching live sources."""

import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path("results/major/history")
BATCH = {"revision": Path("results/revision"), "parallel": Path("results/revision/parallel")}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def members(folder):
    for line in (folder / "sources.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if not Path(name).is_absolute():
            yield name, digest


def legacy_checksums(z):
    # Cover present measurement files; ignore README and archived source-only subtrees.
    # This inventory does not create a source attribution for unversioned runs.
    legacy = sorted(
        i
        for i in z.namelist()
        if i.startswith(("results/coord/", "results/revision/"))
        and not i.endswith(("/", ".md"))
        and Path(i).is_file()
    )
    assert len(legacy) == 95
    return "".join(sha(z.read(i)) + "  " + i + "\n" for i in legacy)


def freeze(src):
    ROOT.mkdir(exist_ok=True, parents=True)
    records = []
    with ZipFile(src) as z:
        with (ROOT / "legacy_files.sha256").open("x") as f:
            f.write(legacy_checksums(z))
        index = {sha(z.read(i)): i for i in z.namelist() if not i.endswith("/")}
        for batch, folder in BATCH.items():
            items = dict(members(folder))
            assert len(items) == 10
            assert z.read(str(folder / "sources.sha256")) == (folder / "sources.sha256").read_bytes()
            extra = (
                [
                    "scripts/reset_env.sh",
                    "src/reset/pack.cuh",
                    "results/coord/trace.csv",
                    "results/coord/fresh.txt",
                    "results/coord/cross.txt",
                ]
                if batch == "revision"
                else []
            )
            with ZipFile(ROOT / (batch + ".zip"), "x") as dst:
                for name in sorted([*items, *extra]):
                    member = index[items[name]] if name in items else name
                    data = z.read(member)
                    info = ZipInfo(name)
                    dst.writestr(info, data, compress_type=ZIP_DEFLATED)
                    records.append(
                        [
                            batch,
                            name,
                            member,
                            sha(data),
                            "historical" if name in items else "additional",
                            sha(Path(name).read_bytes()),
                        ]
                    )
    with (ROOT / "snapshot.csv").open("x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            ["batch", "path", "archive_member", "sha256", "source", "working_tree_before_major_sha256"]
        )
        w.writerows(records)


def verify():
    legacy = (ROOT / "legacy_files.sha256").read_text().splitlines()
    assert len(legacy) == 95 and len(set(legacy)) == 95
    for row in legacy:
        value, name = row.split(maxsplit=1)
        assert sha(Path(name).read_bytes()) == value, name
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
        print(batch, "checklist", len(historical), "additional", len(recorded) - len(historical), "verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recover", type=Path, help="initial import only, never overwrites an archive")
    args = ap.parse_args()
    if args.recover:
        freeze(args.recover)
    verify()
