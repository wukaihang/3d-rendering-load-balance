"""Chapter 3 experiment harness (main + 对比 + 消融).

Runs the pre-render determination (3-1), the versioned update layer (3-2), the
end-to-end decision (3.4), the encoding comparison (4:4:4 / RGB lossless /
sparse lossless / 4:2:0 baselines), the 3-1 determination comparison (full
redraw / ROI / history intersection) and the C3-E5 ablation (remove update
layer / cross-frame persistence / direction constraint).  The expensive
analyses are parallelised across processes.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common import io
from . import compare, determine, e2e, predict, update_layer


def _analyze_update(job):
    out, ds, tr, mode = job
    rows, base_b = update_layer.analyze(out, ds, tr, mode, 1920)
    return ds, tr, mode, update_layer.summarize(rows, base_b, mode)


def _compare_job(job):
    out, ds, tr = job
    return ds, tr, compare.compare(out, ds, tr), compare.ablation(out, ds, tr)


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

    # 3-2 comparison (encoding baselines) + C3-E5 ablation -- parallel.
    cmp_path = report / "ch3_compare.csv"
    abl_path = report / "ch3_ablation.csv"
    cmp_jobs = [(out, ds, tr) for ds in datasets for tr in scripts]
    with cmp_path.open("w", newline="") as fcmp, abl_path.open("w", newline="") as fabl:
        cmp_fields = ["ds", "tr", "base_mode", "scheme", "changed", "flipped",
                      "base_bytes", "repair_bytes", "total_bytes", "keeping_rate"]
        cmp_w = csv.DictWriter(fcmp, fieldnames=cmp_fields, lineterminator="\n")
        cmp_w.writeheader()
        abl_w = csv.writer(fabl, lineterminator="\n")
        abl_w.writerow(["ds", "tr", "ablation", "changed", "flipped", "base_bytes",
                        "repair_bytes", "total_bytes", "keeping_rate"])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for ds, tr, rows, abl in pool.map(_compare_job, cmp_jobs):
                for r in rows:
                    cmp_w.writerow({k: r.get(k) for k in cmp_fields})
                fcmp.flush()
                for name, v in abl.items():
                    abl_w.writerow([ds, tr, name, v["changed"], v["flipped"], v["base_bytes"],
                                    v["repair_bytes"], v["total_bytes"], round(v["keeping_rate"], 6)])
                fabl.flush()

    # 3-1 determination comparison (判定对照).
    det_path = report / "ch3_determine.csv"
    with det_path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ds", "tr", "width", "scheme", "frames", "reuse", "false_reuse",
                         "reuse_fraction", "false_reuse_fraction"])
        for ds in datasets:
            for tr in scripts:
                for w in (960, 1920):
                    schemes, tiles = determine.determine(out, ds, tr, w)
                    for r in determine.aggregate(schemes, tiles):
                        writer.writerow([ds, tr, w, r["scheme"], r["frames"], r["reuse"],
                                         r["false_reuse"], round(r["reuse_fraction"], 6),
                                         round(r["false_reuse_fraction"], 6)])
    return {"predict": pred_path, "update": up_path, "e2e": e2e_path,
            "compare": cmp_path, "ablation": abl_path, "determine": det_path}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="render_session output directory")
    ap.add_argument("report", type=Path, help="directory for result CSVs")
    ap.add_argument("--datasets", help="comma list, default R1,R2")
    ap.add_argument("--scripts", help="comma list, default all six")
    ap.add_argument("--base-modes", help="comma list, default 420,lowres")
    ap.add_argument("--workers", type=int, default=16, help="parallel workers")
    args = ap.parse_args()
    datasets = args.datasets.split(",") if args.datasets else None
    scripts = args.scripts.split(",") if args.scripts else None
    modes = args.base_modes.split(",") if args.base_modes else None
    run(args.out, args.report, datasets, scripts, None, modes, args.workers)
    print("wrote", args.report)
