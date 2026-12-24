"""Chapter 3 comparison (对比) and ablation (消融) experiments.

The pre-registration criterion of 3-2 requires, at equal total bytes / equal
operation-keeping rate, beating the strong same-family baselines:

  * 4:4:4 (YCbCr, no chroma subsampling),
  * RGB lossless,
  * sparse lossless stream (full first frame + every changed pixel, exact),
  * previous-frame repair (base stream + repair *all* changed pixels).

The 3-2 method (direction-preserving update layer) repairs *only* the tiles
whose direction the base stream would flip, and keeps those tiles across frames
until their content changes.  The ablation removes one component at a time:

  * no update layer (base stream only),
  * no cross-frame persistence (re-send every event),
  * no direction constraint (repair all changed pixels, not only flipped).

All baselines are deterministic (no external codec) so the numbers are exactly
reproducible with the bundled data.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from ..common import base_stream, io

PATCH = 16


def _dist2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a.astype(np.int64) - b.astype(np.int64)
    return (d * d).sum(axis=-1)


def _scheme(out: Path, ds: str, tr: str, base_mode: str, repair: str, persist: bool, w: int = 1920):
    """Return (changed, flipped, flipped_after, base_bytes, repair_bytes).

    ``repair`` is ``none`` / ``direction`` (only flipped tiles) / ``all`` (all
    changed tiles); ``persist`` keeps repair tiles across frames.  ``flipped`` is
    the base-stream failure count and ``flipped_after`` the count measured after
    the repair patches are composited (computed, not asserted).
    """
    truth = io.load_rgba(out, ds, tr, w)
    h, wpx = truth.shape[1], truth.shape[2]
    decoded = np.stack([base_stream.decode(truth[f], base_mode) for f in range(120)])
    base_bytes = sum(base_stream.payload(truth[f], base_mode) for f in range(120))

    ny, nx = (h + PATCH - 1) // PATCH, (wpx + PATCH - 1) // PATCH
    cache = {} if persist else None
    changed_total = flipped_total = flipped_after_total = 0
    repair_bytes = 0
    for frame, op, pixels, colors in io.read_diff(out, ds, tr, w):
        if pixels.size == 0:
            continue
        X = truth[frame][..., :3]
        Y = decoded[frame]
        B = X.copy().reshape(-1, 3)
        B[pixels] = (colors & 0xFFFFFF).view(np.uint8).reshape(-1, 4)[:, :3]
        B = B.reshape(h, wpx, 3)
        Xf = X.reshape(-1, 3)
        dx = _dist2(Y.reshape(-1, 3)[pixels], Xf[pixels])
        db = _dist2(Y.reshape(-1, 3)[pixels], B.reshape(-1, 3)[pixels])
        flipped = pixels[dx >= db]
        changed_total += pixels.size
        flipped_total += flipped.size
        if repair == "none":
            flipped_after_total += flipped.size
            continue
        target = flipped if repair == "direction" else pixels
        py, px = divmod(target, wpx)
        tiles = np.unique((py // PATCH) * nx + (px // PATCH))
        ty, tx = divmod(tiles, nx)
        patched_this = set()
        for i in range(tiles.size):
            y0, x0 = ty[i] * PATCH, tx[i] * PATCH
            patch = truth[frame][y0 : y0 + PATCH, x0 : x0 + PATCH, :3].tobytes()
            if cache is not None:
                if cache.get((ty[i], tx[i])) == patch:
                    continue
                cache[(ty[i], tx[i])] = patch
            patched_this.add((int(ty[i]), int(tx[i])))
            repair_bytes += 4 + len(zlib.compress(patch, 1))

        # Honest post-repair measurement: a changed pixel is kept iff its tile is
        # covered by a valid patch (exact truth) or its base value is already
        # closer to X than to B.
        py, px = divmod(pixels, wpx)
        tile_ids = (py // PATCH) * nx + (px // PATCH)
        unique_tiles, inverse = np.unique(tile_ids, return_inverse=True)
        valid = np.zeros(unique_tiles.size, dtype=bool)
        for i, tid in enumerate(unique_tiles):
            tyi, txi = divmod(int(tid), nx)
            y0, x0 = tyi * PATCH, txi * PATCH
            patch = truth[frame][y0 : y0 + PATCH, x0 : x0 + PATCH, :3].tobytes()
            if cache is not None:
                valid[i] = cache.get((tyi, txi)) == patch
            else:
                valid[i] = (tyi, txi) in patched_this
        covered = valid[inverse]
        uncovered = pixels[~covered]
        if uncovered.size:
            d2 = _dist2(Y.reshape(-1, 3)[uncovered], Xf[uncovered])
            b2 = _dist2(Y.reshape(-1, 3)[uncovered], B.reshape(-1, 3)[uncovered])
            flipped_after_total += int((d2 >= b2).sum())
    return changed_total, flipped_total, flipped_after_total, base_bytes, repair_bytes


def _sparse_lossless(out: Path, ds: str, tr: str, w: int = 1920):
    """Sparse lossless stream: full first frame + exact changed pixels."""
    truth = io.load_rgba(out, ds, tr, w)
    total = base_stream.payload_rgb_lossless(truth[0])
    for frame, op, pixels, colors in io.read_diff(out, ds, tr, w):
        if pixels.size == 0:
            continue
        idx = np.sort(pixels)
        delta = np.empty_like(idx, dtype=np.uint32)
        delta[0] = idx[0]
        delta[1:] = idx[1:] - idx[:-1]
        rgb = (colors & 0xFFFFFF).view(np.uint8).reshape(-1, 4)[:, :3]
        order = np.argsort(pixels)
        rgb = rgb[order]
        total += 4 + len(zlib.compress(delta.tobytes() + rgb.tobytes(), 1))
    return total


def compare(out: Path, ds: str, tr: str, base_modes=("420", "444"), w: int = 1920) -> list[dict]:
    rows = []
    # standalone lossless baselines
    rows.append({
        "ds": ds, "tr": tr, "base_mode": "-", "scheme": "rgb_lossless",
        "changed": -1, "flipped": -1,
        "base_bytes": 0, "repair_bytes": 0,
        "total_bytes": sum(base_stream.payload_rgb_lossless(io.load_rgba(out, ds, tr, w)[f]) for f in range(120)),
        "keeping_rate": 1.0,
    })
    rows.append({
        "ds": ds, "tr": tr, "base_mode": "-", "scheme": "sparse_lossless",
        "changed": -1, "flipped": -1, "base_bytes": 0, "repair_bytes": 0,
        "total_bytes": _sparse_lossless(out, ds, tr, w), "keeping_rate": 1.0,
    })
    for base_mode in base_modes:
        for repair, persist, scheme in (
            ("none", False, f"{base_mode}"),
            ("direction", True, f"{base_mode}+update"),
            ("direction", False, f"{base_mode}+update_nopersist"),
            ("all", True, f"{base_mode}+all_changed"),
        ):
            changed, flipped, flipped_after, base_b, rep_b = _scheme(out, ds, tr, base_mode, repair, persist, w)
            rows.append({
                "ds": ds, "tr": tr, "base_mode": base_mode, "scheme": scheme,
                "changed": changed, "flipped": flipped,
                "base_bytes": base_b, "repair_bytes": rep_b,
                "total_bytes": base_b + rep_b,
                "keeping_rate": 1 - flipped_after / changed if changed else 1.0,
            })
    return rows


def ablation(out: Path, ds: str, tr: str, base_mode: str = "420", w: int = 1920) -> dict:
    """C3-E5: component ablation (去更新层 / 去跨帧持久 / 去方向约束)."""
    schemes = {
        "full": ("direction", True),
        "no_persistence": ("direction", False),
        "no_direction": ("all", True),
        "no_update": ("none", False),
    }
    out_rows = {}
    for name, (repair, persist) in schemes.items():
        changed, flipped, flipped_after, base_b, rep_b = _scheme(out, ds, tr, base_mode, repair, persist, w)
        out_rows[name] = {
            "changed": changed, "flipped": flipped,
            "base_bytes": base_b, "repair_bytes": rep_b, "total_bytes": base_b + rep_b,
            "keeping_rate": 1 - flipped_after / changed if changed else 1.0,
        }
    return out_rows
