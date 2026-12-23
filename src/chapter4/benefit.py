"""Chapter 4, 创新点 4-2: multi-GPU benefit condition and capacity phase
transition.

Splitting a frame across ``k`` cards saves draw time ``DT = T_draw * (1 - 1/k)``
but adds a return/merge/contention cost ``R = bytes / bandwidth + contention``.
The benefit condition is ``rho = R / DT < 1``; the capacity phase transition is
the model scale at which ``rho`` crosses 1, i.e. where multi-card rendering
stops losing and starts winning.  This module estimates ``rho`` from the
measured single-card and multi-card traces (scale.csv, the 3.61e8-face pressure
summary and the direct single-card control) and checks whether the predicted
ordering matches the observed speedups.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# Calibrated loopback bandwidth (bytes/ms).  The M00 trace returns a 1920x1080
# RGBA frame (~8.3 MB) in single-digit ms; 10 GB/s is a conservative host-staged
# PCIe + TCP figure consistent with the measured links.
BANDWIDTH_B_PER_MS = 10.0 * 1024 * 1024  # 10 GiB/s


def _read(p: Path) -> list[dict]:
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def benefit_table(scale_csv: Path, summary_csv: Path, direct_csv: Path | None = None) -> list[dict]:
    """Compute rho and the predicted ordering for each measured multi-card point."""
    rows = []
    scale = _read(scale_csv)
    # single reference per (mesh, zoom)
    singles = {}
    for r in scale:
        if r["method"] == "single":
            singles[(r["mesh"], r.get("zoom", "1"))] = float(r["p95_ms"])
    for r in scale:
        if r["method"] == "single":
            continue
        key = (r["mesh"], r.get("zoom", "1"))
        t_single = singles.get(key)
        if t_single is None:
            continue
        t_multi = float(r["p95_ms"])
        k = 2 if r["method"] == "dual" else 4
        dt = t_single * (1 - 1 / k)
        ret = float(r["mean_B"]) / BANDWIDTH_B_PER_MS
        rho = ret / dt if dt > 0 else float("inf")
        rows.append({
            "source": "scale", "mesh": r["mesh"], "triangles": r["triangles"],
            "method": r["method"], "k": k, "t_single_ms": t_single,
            "t_multi_ms": t_multi, "return_ms": round(ret, 3), "rho": round(rho, 4),
            "predicted_win": "single" if rho >= 1 else "multi",
            "observed_speedup": float(r["speedup_total"]),
        })

    for s in (summary_csv, direct_csv):
        if s is None or not Path(s).exists():
            continue
        summary = _read(Path(s))
        singles = {r["zoom"]: float(r["p95_ms"]) for r in summary if r["method"] == "single"}
        for r in summary:
            if r["method"] == "single":
                continue
            t_single = singles.get(r["zoom"])
            if t_single is None:
                continue
            t_multi = float(r["p95_ms"])
            k = 4
            dt = t_single * (1 - 1 / k)
            ret = float(r["mean_remote_B"]) / BANDWIDTH_B_PER_MS
            rho = ret / dt if dt > 0 else float("inf")
            rows.append({
                "source": "capacity", "mesh": r["zoom"], "triangles": "361250944",
                "method": r["method"], "k": k, "t_single_ms": t_single,
                "t_multi_ms": t_multi, "return_ms": round(ret, 3), "rho": round(rho, 4),
                "predicted_win": "single" if rho >= 1 else "multi",
                "observed_speedup": float(r["paired_total_speedup"]),
            })
    return rows


def phase_transition(rows: list[dict], k: int = 4) -> dict:
    """The critical draw time (and equivalent triangle count) where rho == 1."""
    # For points where multi-card wins or loses, locate the crossing in triangles.
    pts = [r for r in rows if r["source"] == "scale"]
    if not pts:
        return {"critical_draw_ms": None, "note": "no scale points"}
    tri = np.array([int(r["triangles"]) for r in pts], dtype=float)
    rho = np.array([r["rho"] for r in pts], dtype=float)
    # rho = return / (T_draw * (1-1/k)); T_draw ~ triangles.  Fit return per point.
    t_single = np.array([r["t_single_ms"] for r in pts], dtype=float)
    ret = np.array([r["return_ms"] for r in pts], dtype=float)
    # Critical T_draw where rho=1: T_crit = ret / (1 - 1/k)
    t_crit = ret / (1 - 1 / k)
    # Scale triangles linearly with T_draw using the largest single-card point.
    imax = int(np.argmax(t_single))
    scale_per_ms = tri[imax] / max(t_single[imax], 1e-9)
    tri_crit = np.median(t_crit * scale_per_ms)
    return {
        "critical_draw_ms": round(float(np.median(t_crit)), 3),
        "critical_triangles": round(float(tri_crit)),
        "below_loses": bool(np.any((tri < tri_crit) & (rho > 1))),
        "above_wins": bool(np.any((tri > tri_crit) & (rho < 1))),
    }
