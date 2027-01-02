"""Diagnose service underestimation and late card cycles in the paired long run."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import report
from replay import BUDGET, check, d, percentile, record_reader, rounded

OUT = d.RESULTS / "feedback-ticks"


def measure(folder, row):
    path = folder / f"{int(row['block']):04d}.zip"
    check(d.digest(path) == row["sha256"], "archive hash")
    label = {k: row[k] for k in ("block", "seed", "policy")}
    raw, corrected, margins = [], [], []
    late_cycles = []
    with ZipFile(path) as archive:
        for gpu in d.GPUS:
            ticks = record_reader(
                archive,
                gpu,
                "ticks",
                "lag_ms,decision_ms,scale,estimated_ms,service_ms",
            )
            latest = [0.0] * 3600
            late = [0] * 3600
            frames = record_reader(
                archive, gpu, "frames", "tick,session,input,table,build,start_ms,end_ms"
            )
            for t, _, _, _, _, _, end in frames:
                index = int(t)
                latest[index] = float(end)
                late[index] += latest[index] > BUDGET
            for index, fields in zip(range(3600), ticks, strict=True):
                lag, decision, scale, estimated, service = map(float, fields)
                forecast = scale * estimated
                raw.append(service - estimated)
                corrected.append(service - forecast)
                margins.append(lag + forecast)
                check(latest[index] > 0, "missing card cycle")
                if late[index]:
                    late_cycles.append(
                        rounded(
                            {
                                **label,
                                "gpu": gpu,
                                "tick": index,
                                "late": late[index],
                                "lag_ms": lag,
                                "decision_ms": decision,
                                "predicted_ms": forecast,
                                "service_ms": service,
                                "last_response_ms": latest[index],
                                "residual_ms": service - forecast,
                            }
                        )
                    )
    result = {
        **label,
        "sha256": row["sha256"],
        "card_cycles": len(raw),
        "forecast_over_target": sum(x > BUDGET - 6 for x in margins),
        "late_cycles": len(late_cycles),
        "late": sum(r["late"] for r in late_cycles),
    }
    for label, errors in (("raw", raw), ("corrected", corrected)):
        result[label + "_mae_ms"] = sum(map(abs, errors)) / len(errors)
        result[label + "_under_p95_ms"] = max(0, percentile(errors, 0.95))
        result[label + "_under_over_6ms"] = sum(x > 6 for x in errors)
    return rounded(result), late_cycles


def export(folder, out):
    index = d.read(folder / "blocks.csv")
    check(len(index) == 180, "incomplete feedback run")
    with ProcessPoolExecutor(max_workers=4) as pool:
        samples = list(pool.map(measure, repeat(folder), index))
    blocks = [block for block, _ in samples]
    late = [cycle for _, cycles in samples for cycle in cycles]
    out.mkdir(exist_ok=True, parents=True)
    report.v.store(out / "prediction.csv", report.v.csv_bytes(blocks))
    if late:
        report.v.store(out / "late_cycles.csv", report.v.csv_bytes(late))
    files = ["late_cycles.csv", "prediction.csv"] if late else ["prediction.csv"]
    report.v.store(out / "SHA256SUMS", report.v.checksums(out, files).encode())


def verify(out, folder):
    report.v.check_hashes(out)
    records = d.read(out / "prediction.csv")
    late = d.read(out / "late_cycles.csv") if (out / "late_cycles.csv").exists() else []
    index = d.read(folder / "blocks.csv")
    summaries = d.read(folder / "summary.csv")
    check(len(records) == 180, "missing prediction rows")
    for row, original, summary in zip(records, index, summaries, strict=True):
        check(
            all(row[k] == original[k] for k in ("block", "seed", "policy", "sha256")),
            "different trajectory",
        )
        check(
            int(row["card_cycles"]) == 14400 and row["late"] == summary["late"],
            "counts",
        )
        subset = [r for r in late if r["block"] == row["block"]]
        for r in subset:
            check(
                (r["policy"], r["seed"]) == (row["policy"], row["seed"])
                and int(r["gpu"]) in d.GPUS
                and 0 <= int(r["tick"]) < 3600
                and float(r["last_response_ms"]) > BUDGET
                and abs(
                    float(r["residual_ms"])
                    - float(r["service_ms"])
                    + float(r["predicted_ms"])
                )
                <= 2e-6,
                "late cycle details",
            )
        check(
            len(subset) == int(row["late_cycles"])
            and sum(int(r["late"]) for r in subset) == int(row["late"]),
            "late cycles",
        )
    check(len(late) == sum(int(r["late_cycles"]) for r in records), "unmatched cycle")
    for policy in ("immediate", "rolling", "no_feedback"):
        subset = [r for r in records if r["policy"] == policy]
        print(policy, len(subset))
        for name in (
            "raw_mae_ms",
            "corrected_mae_ms",
            "raw_under_p95_ms",
            "corrected_under_p95_ms",
        ):
            print(name, median(float(r[name]) for r in subset))
        for name in (
            "raw_under_over_6ms",
            "corrected_under_over_6ms",
            "forecast_over_target",
            "late_cycles",
            "late",
        ):
            print(name, sum(int(r[name]) for r in subset))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument(
        "--raw", type=Path, help="extract from verified long-run frame logs"
    )
    args = cli.parse_args()
    if args.raw:
        export(args.raw, args.out)
    verify(args.out, args.raw or report.original.ROOT / report.FEEDBACK)
