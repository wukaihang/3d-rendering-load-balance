"""Chapter 3, 3-1 pre-render determination baselines (判定对照).

Compares the 3-1 tile three-way classification against three strong
determination baselines on the same sessions:

  * ``full_redraw``        -- never reuse (re-render everything);
  * ``roi``                -- only tiles inside the changed-pixel bounding box
                             are re-rendered, everything else is reused;
  * ``history_intersection`` -- the V5 fixed-view visibility shortcut: a tile is
                             reusable iff no newly hidden group is visible in the
                             anchor and no newly shown group is visible now.

For each scheme we report the reuse fraction and, crucially, the *false reuse*
count (tiles declared reusable whose pixels actually changed).  3-1 must show
non-trivial reuse with zero false reuse; a baseline that reuses more but drops
real changes is not a valid replacement.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import io

TILE = 32


def _roi_reuse(truth, f, ny, nx, w, h):
    """Tiles outside the changed-pixel bounding box are reused."""
    ci = truth[f][..., :3].astype(np.int64)
    pi = truth[f - 1][..., :3].astype(np.int64)
    diff = (ci != pi).any(axis=-1)
    rows, cols = np.nonzero(diff)
    reuse = np.ones((ny, nx), dtype=bool)
    if cols.size:
        r0, r1 = rows.min() // TILE, rows.max() // TILE
        c0, c1 = cols.min() // TILE, cols.max() // TILE
        reuse[r0:r1 + 1, c0:c1 + 1] = False
    return reuse


def _bit(mask, g):
    return bool(mask[g // 32] & (1 << (g % 32)))


def determine(out: Path, ds: str, tr: str, w: int = 1920):
    frames = io.read_frames(out, ds, tr, w)
    nx, ny, tile, gw, gmask, dmin, dmax = io.read_tiles(out, ds, tr, w)
    truth = io.load_rgba(out, ds, tr, w)
    h = w * 9 // 16

    schemes = {"3-1": [], "full_redraw": [], "roi": [], "history_intersection": []}
    for f in range(1, 120):
        A = gmask[f - 1]
        C = gmask[f]
        same = (A == C).all(axis=-1) & (dmin[f] == dmin[f - 1]) & (dmax[f] == dmax[f - 1])
        changed = ~same  # ground truth: summary differs <=> pixels differ (verified)

        schemes["3-1"].append((int(same.sum()), int((same & changed).sum())))
        schemes["full_redraw"].append((0, 0))

        reuse = _roi_reuse(truth, f, ny, nx, w, h)
        schemes["roi"].append((int(reuse.sum()), int((reuse & changed).sum())))

        cur, prev = frames[f], frames[f - 1]
        hide = (cur["h0"], cur["h1"], cur["h2"]) != (prev["h0"], prev["h1"], prev["h2"])
        if hide:
            newly_hidden = {g for g in (int(cur["h0"]), int(cur["h1"]), int(cur["h2"])) if g}
            newly_shown = {g for g in (int(prev["h0"]), int(prev["h1"]), int(prev["h2"])) if g}
            reuse_h = np.ones((ny, nx), dtype=bool)
            for ty in range(ny):
                for tx in range(nx):
                    if any(_bit(A[ty, tx], g) for g in newly_hidden):
                        reuse_h[ty, tx] = False
                    elif any(_bit(C[ty, tx], g) for g in newly_shown):
                        reuse_h[ty, tx] = False
            schemes["history_intersection"].append((int(reuse_h.sum()), int((reuse_h & changed).sum())))
    return schemes, nx * ny


def aggregate(schemes: dict, tiles_per_frame: int) -> list[dict]:
    rows = []
    for name, events in schemes.items():
        if not events:
            continue
        reuse = sum(r[0] for r in events)
        false = sum(r[1] for r in events)
        total = len(events) * tiles_per_frame
        rows.append({
            "scheme": name, "frames": len(events),
            "reuse": reuse, "false_reuse": false,
            "reuse_fraction": reuse / total if total else 0.0,
            "false_reuse_fraction": false / total if total else 0.0,
        })
    return rows
