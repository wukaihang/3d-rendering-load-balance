"""Chapter 4 experiment harness (main + 对比 + 消融).

Runs the capacity model (4-1), the benefit condition & phase transition (4-2),
the XOR-triplet hard work point, the online dispatcher and its fixed-sharding
baselines (equal / heat / affinity / full-window replay, 4-3) and the C4-E6
reconfiguration ablation (moving hotspot / sync recovery / phase switch /
tenant departure; static vs online).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import baselines, benefit, capacity, online, workpoint


def run(repo: Path, report: Path):
    report.mkdir(parents=True, exist_ok=True)
    m00 = repo / "data/m00"
    scale = repo / "data/scale.csv"
    summary = repo / "data/summary.csv"
    direct = repo / "data/direct_summary.csv"

    # 4-1 capacity model: calibrate + held-out prediction.
    rows = capacity.load_rows(m00)
    held = capacity.heldout(rows)
    with (report / "ch4_capacity_heldout.json").open("w") as f:
        json.dump(held, f, indent=2)

    cal = capacity.calibrate(rows)
    with (report / "ch4_capacity.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["gpus", "mode", "hz", "tenants", "worst_p95_ms", "worst_late_pct", "pass_tenants", "all_pass"])
        for g in (2, 3, 4):
            for mode in ("hot", "wide"):
                r = capacity.capacity(cal, capacity.TENANTS, 60, g, mode, None)
                w.writerow([g, mode, 60, capacity.TENANTS, round(r["worst_p95_ms"], 2),
                            round(r["worst_late_pct"], 4), r["pass_tenants"], r["all_pass"]])
        w.writerow([])
        w.writerow(["fit_gpus", "pred_gpus", "pred_worst_p95_ms", "pred_pass", "obs_worst_p95_ms", "obs_pass"])
        for fit, v in held.items():
            for n, (pp, ppass) in v["predict"].items():
                op, opass = v["observed"][n]
                w.writerow([fit, n, pp, ppass, op, opass])

    # 4-2 benefit condition & phase transition.
    rows_b = benefit.benefit_table(scale, summary, direct)
    with (report / "ch4_benefit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys()) if rows_b else [], lineterminator="\n")
        if rows_b:
            w.writeheader()
            w.writerows(rows_b)
    trans = benefit.phase_transition(rows_b)
    with (report / "ch4_phase_transition.json").open("w") as f:
        json.dump(trans, f, indent=2)

    # 4-3 semi-synthetic XOR triplet hard work point + online dispatcher + baselines.
    stats = {"xor": None, "natural": None}
    for name, flag in (("xor", True), ("natural", False)):
        tr = workpoint.trace(12, 224, xor=flag)
        stats[name] = workpoint.statistics(tr, xor=flag)

    with (report / "ch4_workpoint.json").open("w") as f:
        json.dump(stats, f, indent=2)

    # 4-3 online comparison (fixed equal / simple / heat / affinity / replay vs online).
    with (report / "ch4_online_compare.csv").open("w", newline="") as f:
        fields = ["workpoint", "scheme", "worst_p95_ms", "worst_late_pct", "pass_tenants", "fairness"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for flag in (True, False):
            tr = workpoint.trace(12, 224, xor=flag)
            for r in baselines.compare(tr, cal, xor=flag):
                w.writerow({k: r.get(k) for k in fields})

    # 4-6 reconfiguration ablation (static vs online under workload change).
    tr = workpoint.trace(12, 224, xor=True)
    with (report / "ch4_reconfig.csv").open("w", newline="") as f:
        fields = ["scenario", "static_worst_p95_ms", "static_pass",
                  "online_worst_p95_ms", "online_pass"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in baselines.reconfiguration(tr, cal):
            w.writerow({k: r[k] for k in fields})

    # 4-3 steady-state hard work point: shared hotspot (multi-seed medians).
    with (report / "ch4_shared_hotspot.csv").open("w", newline="") as f:
        fields = ["hot_tenants", "equal", "simple", "heat", "affinity", "online"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for hot_n in (4, 6, 8):
            m = baselines.shared_hotspot_compare(cal, hot_tenants=hot_n)
            w.writerow({"hot_tenants": hot_n, **m})
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path, help="project root (contains outputs/)")
    ap.add_argument("report", type=Path, help="directory for result files")
    args = ap.parse_args()
    run(args.repo, args.report)
    print("wrote", args.report)
