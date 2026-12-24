"""Chapter 3: C1 exact validity certificate (consumes ``.cert`` artefacts).

``render_session.cu`` emits, per frame, the anchor-frame index and a per-tile
reuse mask produced by the exact certificate (``certificate.hpp``).  This module
reads that mask and measures its *false reuse* against the pixel ground truth: a
tile declared reusable must be pixel-identical to the anchor frame it would copy
from.  The exact certificate must achieve zero false reuse, whereas the weak
summary (group mask + depth interval) does not on the clip operation.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from ..common import io

TILE = 32
F = 120


def read_cert(out: Path, ds: str, tr: str, w: int):
    """Return ``(anchors[F], mask[F, ny, nx], nx, ny)`` from the .cert artefact."""
    nx, ny, tile, *_ = io.read_tiles(out, ds, tr, w)
    nt = nx * ny
    p = out / f"{ds}_{tr}_{w}.cert"
    raw = p.read_bytes()
    per = 4 + nt
    if len(raw) != F * per:
        raise ValueError(f"cert size {len(raw)} != {F}*{per} for {ds}_{tr}_{w}")
    anchors = np.empty(F, dtype=np.int32)
    mask = np.empty((F, nt), dtype=bool)
    for i in range(F):
        anchors[i] = struct.unpack_from("<i", raw, i * per)[0]
        mask[i] = np.frombuffer(raw, dtype=np.uint8, count=nt, offset=i * per + 4).astype(bool)
    return anchors, mask.reshape(F, ny, nx), nx, ny


def _tiles_differ(truth: np.ndarray, f: int, a: int, ny: int, nx: int) -> np.ndarray:
    """Per-tile boolean: any pixel differs between frames f and a."""
    ci = truth[f][..., :3].astype(np.int64)
    pi = truth[a][..., :3].astype(np.int64)
    diff = (ci != pi).any(axis=-1)
    h, w = diff.shape
    padded = np.zeros((ny * TILE, nx * TILE), dtype=bool)
    padded[:h, :w] = diff
    return padded.reshape(ny, TILE, nx, TILE).any(axis=(1, 3))


def false_reuse(out: Path, ds: str, tr: str, w: int) -> dict:
    """Measure C1's false reuse: reusable tiles whose pixels differ from the anchor."""
    anchors, mask, nx, ny = read_cert(out, ds, tr, w)
    truth = io.load_rgba(out, ds, tr, w)
    total_reuse = int(mask.sum())
    false = 0
    for f in range(1, F):
        a = int(anchors[f])
        if a == f or not mask[f].any():
            continue
        changed = _tiles_differ(truth, f, a, ny, nx)
        false += int((mask[f] & changed).sum())
    return {
        "reuse": total_reuse,
        "false_reuse": false,
        "reuse_fraction": total_reuse / (F * nx * ny) if F * nx * ny else 0.0,
        "false_reuse_fraction": false / total_reuse if total_reuse else 0.0,
    }


def scheme(out: Path, ds: str, tr: str, w: int) -> list[tuple[int, int]]:
    """Per-frame ``(reuse, false_reuse)`` for frames 1..F-1, matching ``determine``.

    Raises ``FileNotFoundError`` if the .cert artefact is absent (older renderer).
    """
    anchors, mask, nx, ny = read_cert(out, ds, tr, w)
    truth = io.load_rgba(out, ds, tr, w)
    events: list[tuple[int, int]] = []
    for f in range(1, F):
        a = int(anchors[f])
        if a == f or not mask[f].any():
            events.append((0, 0))
            continue
        changed = _tiles_differ(truth, f, a, ny, nx)
        events.append((int(mask[f].sum()), int((mask[f] & changed).sum())))
    return events
