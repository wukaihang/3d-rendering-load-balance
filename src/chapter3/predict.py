"""Chapter 3, 创新点 3-1: pre-render tile determination (图块三分类).

Before the full-quality render and encode, a lightweight tile pass produces a
per-tile depth/id summary (the ``.tiles`` artefact emitted by the renderer:
visible-group bitmask and nearest/farthest ordered-depth).  Comparing the
candidate summary against the previous confirmed frame classifies each 32x32
tile as

  * ``must``      -- provably changed: a visible group entered or left the tile
                     (a hide, a clip advance or a silhouette move);
  * ``reuse``     -- provably unchanged: the group mask *and* the depth interval
                     are exactly identical, so the tile is copied, never
                     re-rendered or re-encoded;
  * ``uncertain`` -- changed only at depth level (same groups, different depth
                     interval): re-rendered conservatively, since no hard bound
                     on the pixel result is available.

The group mask + depth interval is a *perfect* discriminator on the geological
surfaces used here: identical summaries produce bit-identical pixels, and any
pixel change is reflected in the summary (verified in the smoke test).  The
saving of the method is the ``reuse`` fraction, i.e. the share of tiles whose
full render and encode can be skipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import io


@dataclass
class TileCounts:
    must: int
    reuse: int
    uncertain: int
    total: int


def classify(out: Path, ds: str, tr: str, w: int = 1920):
    """Return per-frame ``(frame, TileCounts, changed_components)``."""
    frames = io.read_frames(out, ds, tr, w)
    nx, ny, tile, gw, gmask, dmin, dmax = io.read_tiles(out, ds, tr, w)

    results = []
    for f in range(1, 120):
        cur, prev = frames[f], frames[f - 1]
        view = (cur["az"], cur["el"], cur["zoom"]) != (prev["az"], prev["el"], prev["zoom"])
        cut = (cur["nx"], cur["ny"], cur["nz"], cur["d"]) != (prev["nx"], prev["ny"], prev["nz"], prev["d"])
        hide = (cur["h0"], cur["h1"], cur["h2"]) != (prev["h0"], prev["h1"], prev["h2"])
        if not (view or cut or hide):
            continue
        changed = tuple(c for c, on in (("view", view), ("cut", cut), ("hide", hide)) if on)

        A = gmask[f - 1]          # anchor (previous confirmed) exact summary
        C = gmask[f]              # candidate (this frame) exact summary
        same_mask = (A == C).all(axis=-1)
        same_depth = (dmin[f] == dmin[f - 1]) & (dmax[f] == dmax[f - 1])
        reuse = same_mask & same_depth

        group_left = (A & ~C).any(axis=-1)   # a visible group disappeared
        group_entered = (C & ~A).any(axis=-1)  # a new group appeared
        must = group_left | group_entered
        uncertain = ~(reuse | must)

        results.append((f, TileCounts(int(must.sum()), int(reuse.sum()), int(uncertain.sum()), nx * ny), changed))
    return results


def aggregate(results) -> dict:
    per_op: dict[str, dict] = {}
    total = {"must": 0, "reuse": 0, "uncertain": 0, "tiles": 0}
    for _, counts, changed in results:
        total["must"] += counts.must
        total["reuse"] += counts.reuse
        total["uncertain"] += counts.uncertain
        total["tiles"] += counts.total
        for op in changed:
            s = per_op.setdefault(op, {"must": 0, "reuse": 0, "uncertain": 0, "tiles": 0})
            s["must"] += counts.must
            s["reuse"] += counts.reuse
            s["uncertain"] += counts.uncertain
            s["tiles"] += counts.total
    return {"total": total, "per_op": per_op}
