"""Chapter 3, 3.4: end-to-end on-demand rendering & transmission decision.

Implementation layer (not an innovation point).  Combines the 3-1 pre-render
tile determination (skip rendering/encoding of provably reusable tiles) with
the 3-2 direction-preserving update layer (correct only direction-flipped
tiles).  Accepts the already-computed 3-1 aggregate and 3-2 summary so the
harness never re-runs the expensive analysis.
"""
from __future__ import annotations


def e2e_summary(ds: str, tr: str, base_mode: str, w: int, pred_agg: dict, up_summary: dict) -> dict:
    total = pred_agg["total"]
    tiles = total["tiles"] or 1
    return {
        "ds": ds,
        "tr": tr,
        "width": w,
        "base_mode": base_mode,
        "reuse_fraction": total["reuse"] / tiles,
        "must_fraction": total["must"] / tiles,
        "uncertain_fraction": total["uncertain"] / tiles,
        "events": up_summary.get("events", 0),
        "changed_pixels": up_summary.get("changed_pixels", 0),
        "flipped_pixels": up_summary.get("flipped_pixels", 0),
        "failure_rate_base": up_summary.get("failure_rate_base", 0.0),
        "failure_rate_after": up_summary.get("failure_rate_after", 0.0),
        "base_bytes": up_summary.get("base_bytes", 0),
        "update_bytes": up_summary.get("update_bytes", 0),
        "total_bytes": up_summary.get("total_bytes", 0),
        "first_correct_response_frame": up_summary.get("first_correct_response_frame", -1),
    }
