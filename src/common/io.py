"""Shared IO for the experiment data produced by render_session.cu.

All artefacts are plain binary/CSV and can be read with the standard library
plus NumPy. The formats are:

  .rgba         F x H x W x 4 uint8 truth frames (memmapped)
  .diff         stream of records: <int32 frame><int32 op><int32 n> then
                n * (<uint32 pixel><uint32 rgba>) sparse changed pixels with
                the counterfactual colour for the same pixel.
  .tiles        header <int32 nx><int32 ny><int32 tile><int32 groupWords> then,
                per frame, groupWords*nx*ny uint32 group bits, nx*ny uint32
                nearest-depth bits, nx*ny uint32 farthest-depth bits.
  .clusters.bin per cluster: <int32 group><float32 lo[3]><float32 hi[3]>
  .frames.csv   per frame: frame,az,el,nx,ny,nz,frac,h0,h1,h2,zoom,action
"""
from __future__ import annotations

import csv
import struct
from pathlib import Path

import numpy as np

SCRIPTS = ["W1", "W2", "W5", "W6", "Motion", "Relief"]
OPS = ["view", "cut", "hide", "light"]
DEFAULT_WIDTHS = [1920, 960]
TILE = 32


def rgba_path(out: Path, ds: str, tr: str, w: int) -> Path:
    return out / f"{ds}_{tr}_{w}.rgba"


def load_rgba(out: Path, ds: str, tr: str, w: int) -> np.memmap:
    p = rgba_path(out, ds, tr, w)
    h, F = w * 9 // 16, 120
    return np.memmap(p, mode="r", dtype="uint8", shape=(F, h, w, 4))


def read_frames(out: Path, ds: str, tr: str, w: int) -> list[dict]:
    p = out / f"{ds}_{tr}_{w}.frames.csv"
    with p.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k != "action":
                r[k] = float(r[k])
    return rows


def read_diff(out: Path, ds: str, tr: str, w: int):
    """Yield (frame, op, np.ndarray pixels, np.ndarray colors) per event."""
    p = out / f"{ds}_{tr}_{w}.diff"
    with p.open("rb") as f:
        while True:
            head = f.read(12)
            if not head:
                return
            frame, op, n = struct.unpack("<iii", head)
            buf = f.read(n * 8)
            arr = np.frombuffer(buf, "<u4").reshape(n, 2)
            yield frame, op, arr[:, 0].astype(np.int64), arr[:, 1].astype(np.uint32)


def read_tiles(out: Path, ds: str, tr: str, w: int):
    """Return (nx, ny, tile, groupWords, gmask[F,ny,nx,gw], dmin[F,ny,nx], dmax[...])."""
    p = out / f"{ds}_{tr}_{w}.tiles"
    with p.open("rb") as f:
        nx, ny, tile, gw = struct.unpack("<iiii", f.read(16))
        F = 120
        per = gw * nx * ny + 2 * nx * ny
        raw = np.frombuffer(f.read(F * per * 4), "<u4").reshape(F, per)
    gmask = raw[:, : gw * nx * ny].reshape(F, ny, nx, gw)
    dmin = raw[:, gw * nx * ny : gw * nx * ny + nx * ny].reshape(F, ny, nx)
    dmax = raw[:, gw * nx * ny + nx * ny :].reshape(F, ny, nx)
    return nx, ny, tile, gw, gmask, dmin, dmax


def read_clusters(out: Path, ds: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (group int32[n], lo float32[n,3], hi float32[n,3])."""
    p = out / f"{ds}.clusters.bin"
    raw = p.read_bytes()
    n = len(raw) // 28
    arr = np.frombuffer(raw, "<u4").reshape(n, 7).astype(np.float64)
    group = arr[:, 0].astype(np.int32)
    lo = arr[:, 1:4].astype(np.float32)
    hi = arr[:, 4:7].astype(np.float32)
    return group, lo, hi
