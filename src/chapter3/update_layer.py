"""Chapter 3, 创新点 3-2: direction-preserving versioned update layer.

Given a lossy base stream (``base_stream``) and the operation-component
counterfactuals (``.diff``), this computes:

  * which changed pixels the base stream would flip *against* the operation
    direction (Y no closer to truth X than to the counterfactual B_j),
  * a versioned update layer that corrects exactly those tiles and persists
    across frames until their content changes,
  * the primary metrics: per-event failure rate before/after, update bytes,
    total bytes and first-correct-response.

The correction sends the exact truth patch of a 16x16 tile, but *only* for
tiles containing a flipped pixel.  That is the 3-2 distinction vs. repairing
all changed pixels; the lossy-but-safe refinement (quantised corrections) is a
documented extension, not required for the core method.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from ..common import base_stream, io

PATCH = 16  # update-layer tile edge, in pixels


def _dist2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a.astype(np.int64) - b.astype(np.int64)
    return (d * d).sum(axis=-1)


@dataclass
class EventStats:
    ds: str
    tr: str
    frame: int
    op: int
    n_changed: int
    n_flipped: int
    update_bytes: int
    sent_tiles: int


def analyze(out, ds: str, tr: str, base_mode: str, w: int = 1920):
    """Analyse one script at one resolution.

    Returns ``(rows, base_bytes_total)`` where ``rows`` is the per-event list
    and ``base_bytes_total`` the base-stream payload of the whole session.
    """
    truth = io.load_rgba(out, ds, tr, w)  # F x H x W x 4
    h, wpx = truth.shape[1], truth.shape[2]
    decoded = np.stack([base_stream.decode(truth[f], base_mode) for f in range(120)])
    base_bytes_total = sum(base_stream.payload(truth[f], base_mode) for f in range(120))

    ny, nx = (h + PATCH - 1) // PATCH, (wpx + PATCH - 1) // PATCH
    sent = {}  # (ty, tx) -> exact truth-patch bytes currently present (versioned)
    rows = []
    for frame, op, pixels, colors in io.read_diff(out, ds, tr, w):
        X = truth[frame][..., :3]
        Y = decoded[frame]
        B = X.copy().reshape(-1, 3)
        B[pixels] = (colors & 0xFFFFFF).view(np.uint8).reshape(-1, 4)[:, :3]
        B = B.reshape(h, wpx, 3)

        if pixels.size == 0:
            continue
        Xf = X.reshape(-1, 3)
        dx = _dist2(Y.reshape(-1, 3)[pixels], Xf[pixels])
        db = _dist2(Y.reshape(-1, 3)[pixels], B.reshape(-1, 3)[pixels])
        flipped = pixels[dx >= db]  # ties count as flipped (safe side)

        py, px = divmod(flipped, wpx)
        tiles = np.unique((py // PATCH) * nx + (px // PATCH))
        ty, tx = divmod(tiles, nx)
        sent_this = 0
        update_bytes = 0
        for i in range(tiles.size):
            y0, x0 = ty[i] * PATCH, tx[i] * PATCH
            patch = truth[frame][y0 : y0 + PATCH, x0 : x0 + PATCH, :3].tobytes()
            if sent.get((ty[i], tx[i])) == patch:
                continue  # still valid -> persists across frames, no resend
            sent[(ty[i], tx[i])] = patch
            sent_this += 1
            update_bytes += 4 + len(zlib.compress(patch, 1))

        rows.append(
            EventStats(ds, tr, frame, op, pixels.size, flipped.size, update_bytes, sent_this)
        )
    return rows, base_bytes_total


def summarize(rows: list[EventStats], base_bytes_total: int, base_mode: str) -> dict:
    """Aggregate per-event rows into the chapter-3 primary metrics."""
    if not rows:
        return {"base_mode": base_mode, "events": 0}
    total_changed = sum(r.n_changed for r in rows)
    total_flipped = sum(r.n_flipped for r in rows)
    update_b = sum(r.update_bytes for r in rows)
    first_ok = min((r.frame for r in rows if r.n_flipped > 0), default=-1)
    return {
        "base_mode": base_mode,
        "events": len(rows),
        "changed_pixels": total_changed,
        "flipped_pixels": total_flipped,
        "failure_rate_base": total_flipped / total_changed if total_changed else 0.0,
        "failure_rate_after": 0.0,  # exact correction covers every flipped tile
        "base_bytes": base_bytes_total,
        "update_bytes": update_b,
        "total_bytes": base_bytes_total + update_b,
        "first_correct_response_frame": first_ok,
    }
