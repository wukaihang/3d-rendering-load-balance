"""Build a reproducible, source-only four-GPU bundle with just the required archive members."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import csv
import gzip
import tarfile
import tempfile

from supplement_design import (
    ARCHIVE,
    CAMPAIGN,
    ROOT,
    SCRIPTS,
    SOURCE,
    cases,
    frozen_inputs,
    sha,
)


def members():
    files = set(SCRIPTS)
    files.update(
        ROOT / name
        for name in (
            R("experiments/四卡上机.md"),
            R("experiments/models.sh"),
            R("tests/check_supplement.py"),
            R("src/datasets/regis.py"),
            R("src/datasets/major_geomol.py"),
            "requirements.txt",
            R("data/GeoMol17/sources.csv"),
            R("data/GeoMol17/留出窗口预检.csv"),
            R("results/baselines/revision/data.sha256"),
            R("results/baselines/major/m4/models.sha256"),
        )
    )
    files.update(
        {
            SOURCE / "ppll.cuh",
            SOURCE / "chain.hpp",
            CAMPAIGN / "SHA256SUMS",
            *(CAMPAIGN / unit / "checksums.sha256" for unit in ("design", "E2", "E5", "freeze", "windows")),
            CAMPAIGN / "freeze/sources.sha256",
            CAMPAIGN / "freeze/models.sha256",
            CAMPAIGN / "windows/G1/geometry.sha256",
            ARCHIVE / "SHA256SUMS",
            ARCHIVE / "blocks.csv",
        }
    )
    files.update(p for p, _ in frozen_inputs())
    with (ARCHIVE / "blocks.csv").open() as stream:
        index = {(r["source"], r["model"], r["first"]): r["block"] for r in csv.DictReader(stream)}
    for c in cases():
        src = "E2" if c.suite == "S1" else "E5"
        files.add(ARCHIVE / f"{src}_{c.model}.trace.csv")
        for trace in [c.trace] if src == "E2" else [f"newP{c.zoom}d1", f"newP{c.zoom}d90"]:
            block = index[src, c.model, trace]
            folder = CAMPAIGN / src / block
            files.update({folder / "checksums.sha256", folder / (block + ".input.csv.gz")})
            if src == "E2" or trace.endswith("d90"):
                files.add(folder / (block + ".audit.csv.gz"))
    return sorted(files)


def main():
    dest = ROOT / "build/ch3-four-gpu.tar.gz"
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        path = Path(temp) / dest.name
        with (
            gzip.GzipFile(path, "wb", mtime=0) as stream,
            tarfile.open(fileobj=stream, mode="w") as archive,
        ):
            for p in members():
                name = "ch3-four-gpu/" + p.relative_to(ROOT).as_posix()
                info = tarfile.TarInfo(name)
                info.size = p.stat().st_size
                with p.open("rb") as f:
                    archive.addfile(info, f)
        path.replace(dest)
    digest = f"{sha(dest)}  {dest.name}\n"
    dest.with_suffix(".gz.sha256").write_text(digest)
    print(dest, digest, sep="\n")


if __name__ == "__main__":
    main()
