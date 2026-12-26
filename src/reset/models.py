"""Rebuild US regional meshes from disjoint one-degree Skadi grids."""

import concurrent.futures
import csv
import gzip
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np


def fetch(pair):
    lat, lon = pair
    region = "Rockies" if lon >= 110 else "Plains" if lon >= 99 else "Midwest"
    root = Path("data") / region
    root.mkdir(exist_ok=True)
    name = f"N{lat}W{lon:03d}.hgt.gz"
    url = f"https://s3.amazonaws.com/elevation-tiles-prod/skadi/N{lat}/{name}"
    p = root / name
    if not p.exists():
        temp = str(p) + f".{os.getpid()}.part"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry-all-errors",
                "--retry",
                "5",
                "--max-time",
                "360",
                url,
                "-o",
                temp,
            ],
            check=True,
        )
        Path(temp).replace(p)
    raw = p.read_bytes()
    z = np.frombuffer(gzip.decompress(raw), ">i2").reshape(3601, 3601)
    valid = z != -32768
    n = int((valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]).sum())
    return (
        region,
        name,
        url,
        hashlib.sha256(raw).hexdigest(),
        n * 2,
        n * 20,
        int(z.min()),
        int(z.max()),
    )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        rows = list(
            pool.map(fetch, [(i, j) for i in range(35, 49) for j in range(90, 120)])
        )
    for region in sorted({r[0] for r in rows}):
        path = Path("data") / region / "manifest.csv"
        records = [r for r in rows if r[0] == region]
        if path.exists():
            assert list(csv.reader(path.open()))[1:] == [
                list(map(str, r)) for r in records
            ]
        else:
            with path.open("w") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(
                    ["region", "name", "url", "sha256", "faces", "bytes", "min", "max"]
                )
                w.writerows(records)
        print(region, len(records), sum(r[5] for r in records))
