"""Verify REGIS II and export valid top cells for the renderer and replay."""

import argparse
import csv
import hashlib
import shutil
import urllib.request
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "data/REGIS/REGIS.nc"
URL = "https://www.dinodata.nl/opendap/REGIS/REGIS.nc"
SHA256 = "cb768d6d6d8313052f661fa73e919440dec5e99c6220f29d12a3a5e2cd0792cd"


def verify(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Check REGIS version before re-running, got {digest}")


def get_file():
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    if not MODEL.exists():
        part = MODEL.with_suffix(".nc.part")
        with urllib.request.urlopen(URL, timeout=180) as src, part.open("wb") as f:
            shutil.copyfileobj(src, f)
        verify(part)
        part.rename(MODEL)
    verify(MODEL)


def export(out, model_path=MODEL, layers=132):
    # Keep one top per mapped unit. Use a quad iff all four native samples exist.
    # Row bins permit spatial partitioning without reordering cells between arms.
    rows = [[] for _ in range(3250)]
    with h5py.File(model_path) as model, (out / "layers.csv").open("w") as f:
        assert model["top"].shape == (layers, 3250, 2800)
        assert np.array_equal(model["x"][:], 100 * np.arange(2800))
        assert np.array_equal(model["y"][:], 300000 + 100 * np.arange(3250))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["group", "layer", "samples", "quads", "min_z_m", "max_z_m"])
        for layer in range(layers):
            z = model["top"][layer]
            valid = np.isfinite(z) & (z != -9999)
            assert np.all((z[valid] > -1400) & (z[valid] < 400))
            mask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
            y, x = np.nonzero(mask)
            cells = np.empty((len(x), 5), dtype="<f4")
            cells.view("<u4")[:, 0] = (layer * 3250 + y) * 2800 + x
            for i, (dx, dy) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)], 1):
                cells[:, i] = z[y + dy, x + dx]
            ends = np.cumsum(mask.sum(axis=1))
            for j in np.flatnonzero(mask.any(axis=1)):
                rows[j].append(cells[ends[j - 1] if j else 0 : ends[j]])
            value = model["layer"][layer]
            label = (
                (value if isinstance(value, bytes) else value.tobytes())
                .decode()
                .strip("\x00 ")
            )
            writer.writerow(
                [
                    layer + 1,
                    label,
                    valid.sum(),
                    len(x),
                    z[valid].min() if valid.any() else "",
                    z[valid].max() if valid.any() else "",
                ]
            )
    with (out / "cells.bin").open("wb") as stream:
        for row in rows:
            if row:
                np.concatenate(row).tofile(stream)
    print("Triangles", (out / "cells.bin").stat().st_size // 10, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    directory = parser.parse_args().out.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    get_file()
    export(directory)
