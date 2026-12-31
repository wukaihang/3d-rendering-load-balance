"""Verify the three proposed windows without writing or timing new models.

Run from the repository root in a Python environment with requirements-major.txt.
Arguments are the source directory with the seven ZIP files and the precheck CSV.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import csv
import hashlib
import io
import zipfile

import numpy as np
import tifffile


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def inspect(src, verification):
    locations = {"G0": (10059, 8128), "G1": (6059, 9628), "G2": (14059, 6628)}
    base = Path(R("data/GeoMol17"))
    with (base / "layers.csv").open() as f:
        reference = {r["layer"]: r for r in csv.DictReader(f)}
    with verification.open(encoding="utf-8-sig") as f:
        data = list(csv.reader(f))[1:]
    expected = {(r[0], r[6]): r for r in data}
    require(len(data) == len(expected) == 21, "expected three windows x seven layers")
    sums = {i: 0 for i in locations}
    with (base / "sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    for item in sources:
        name = item["id"].split("hoehe_")[1]
        path = src / Path(item["url"]).name
        with path.open("rb") as file:
            require(hashlib.file_digest(file, "sha256").hexdigest() == item["sha256"], "input digest " + name)
        with zipfile.ZipFile(path) as archive:
            (tfw,) = [p for p in archive.namelist() if p.lower().endswith(".tfw")]
            (tif,) = [p for p in archive.namelist() if p.lower().endswith(".tif")]
            w = list(map(float, archive.read(tfw).split()))
            require(
                w[:4] == [10, 0, 0, -10]
                and abs(w[4] - 2485410.23922) < 0.0001
                and abs(w[5] - 1297524.83672) < 0.0001,
                name,
            )
            with io.BytesIO(archive.read(tif)) as f, tifffile.TiffFile(f) as t:
                page = t.pages[0]
                require(page.dtype == np.dtype("<f4") and float(page.tags[42113].value) < -1e30, name)
                raw = page.asarray(maxworkers=2)
                for window, (x, y) in locations.items():
                    a = raw[y : y + 3250, x : x + 2800][::-1].copy()
                    require(a.shape == (3250, 2800), name)
                    ok = np.isfinite(a) & (a > -1e30)
                    quad = int((ok[1:, 1:] & ok[1:, :-1] & ok[:-1, 1:] & ok[:-1, :-1]).sum())
                    if window == "G0":
                        require(quad == int(reference[name]["quads"]), name)
                    layer_hash = hashlib.sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()
                    values = [
                        window,
                        x,
                        y,
                        round(w[4] + 10 * x, 5),
                        round(w[5] - 10 * (y + 3249), 5),
                        reference[name]["group"],
                        name,
                        quad,
                        int(ok.sum()),
                        layer_hash,
                        item["sha256"],
                    ]
                    require(expected.pop((window, name)) == list(map(str, values)), (window, name))
                    sums[window] += quad
                del raw
    require(not expected, "incomplete source set")
    print("All input checks passed. Valid quads:", sums)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_dir", type=Path)
    p.add_argument("precheck_csv", type=Path)
    args = p.parse_args()
    inspect(args.source_dir, args.precheck_csv)
