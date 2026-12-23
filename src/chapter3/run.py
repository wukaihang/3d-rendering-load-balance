"""Chapter 3 primary experiment harness (, no ablation / no comparison).

Runs the pre-render determination (3-1), the versioned update layer (3-2) and
the end-to-end decision (3.4) over the rendered sessions and writes the primary
metrics.  The expensive 3-2 analysis is parallelised across processes (the host
has many cores); each analysis is computed exactly once.  Baseline arms and the
C3-E5 latency & ablation study are intentionally deferred.
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common import io
from . import e2e, predict, update_layer


def _analyze_update(job):
    out, ds, tr, mode = job
    rows, base_b = update_layer.analyze(out, ds, tr, mode, 1920)
    return ds, tr, mode, update_layer.summarize(rows, base_b, mode)


def run(out: Path, report: Path, datasets=None, scripts=None, widths=None, base_modes=None,
        workers: int = 16):
    datasets = datasets or ["R1", "R2"]
    scripts = scripts or io.SCRIPTS
    widths = widths or [1920, 960]
    base_modes = base_modes or ["420", "lowres"]
    report.mkdir(parents=True, exist_ok=True)

    # 3-1 pre-render determination (per model / script / resolution) -- once.
    pred_path = report / "ch3_predict.csv"
    pred_agg = {}
    with pred_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ds", "tr", "width", "op", "must", "reuse", "uncertain", "tiles"])
        for ds in datasets:
            for tr in scripts:
                for w in widths:
                    agg = predict.aggregate(predict.classify(out, ds, tr, w))
                    pred_agg[ds, tr, w] = agg
                    t = agg["total"]
                    writer.writerow([ds, tr, w, "total", t["must"], t["reuse"], t["uncertain"], t["tiles"]])
                    for op, s in agg["per_op"].items():
                        writer.writerow([ds, tr, w, op, s["must"], s["reuse"], s["uncertain"], s["tiles"]])

    # 3-2 update layer (per model / script / base mode, at 1080p) -- parallel.
    jobs = [(out, ds, tr, mode) for ds in datasets for tr in scripts for mode in base_modes]
    up_summary = {}
    up_path = report / "ch3_update.csv"
    with up_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ds", "tr", "base_mode", "events", "changed_pixels", "flipped_pixels",
                         "failure_rate_base", "failure_rate_after", "base_bytes", "update_bytes",
                         "total_bytes", "first_correct_response_frame"])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for ds, tr, mode, s in pool.map(_analyze_update, jobs):
                up_summary[ds, tr, mode] = s
                writer.writerow([ds, tr, mode, s.get("events", 0), s.get("changed_pixels", 0),
                                 s.get("flipped_pixels", 0), round(s.get("failure_rate_base", 0), 6),
                                 s.get("failure_rate_after", 0), s.get("base_bytes", 0),
                                 s.get("update_bytes", 0), s.get("total_bytes", 0),
                                 s.get("first_correct_response_frame", -1)])
                f.flush()

    # 3.4 end-to-end decision (1080p) -- reuses the aggregates above.
    e2e_path = report / "ch3_e2e.csv"
    with e2e_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        header = None
        for ds in datasets:
            for tr in scripts:
                for mode in base_modes:
                    row = e2e.e2e_summary(ds, tr, mode, 1920, pred_agg[ds, tr, 1920], up_summary[ds, tr, mode])
                    if header is None:
                        header = list(row.keys())
                        writer.writerow(header)
                    writer.writerow([row[k] for k in header])
    return {"predict": pred_path, "update": up_path, "e2e": e2e_path}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="render_session output directory")
    ap.add_argument("report", type=Path, help="directory for result CSVs")
    ap.add_argument("--datasets", help="comma list, default R1,R2")
    ap.add_argument("--scripts", help="comma list, default all six")
    ap.add_argument("--base-modes", help="comma list, default 420,lowres")
    ap.add_argument("--workers", type=int, default=16, help="parallel update-layer workers")
    args = ap.parse_args()
    datasets = args.datasets.split(",") if args.datasets else None
    scripts = args.scripts.split(",") if args.scripts else None
    modes = args.base_modes.split(",") if args.base_modes else None
    run(args.out, args.report, datasets, scripts, None, modes, args.workers)
    print("wrote", args.report)
