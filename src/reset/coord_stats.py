"""Recompute paired effects. The unit is a whole trace, never a pixel or frame."""

import sys
from pathlib import Path

import pandas as pd


def check(ok, label):
    if not ok:
        raise ValueError(label)


def batch_tables(root, line):
    batch, model, cases, repeats, copies, *arms = line.split()
    d = pd.read_csv(root / f"{batch}.csv.gz", dtype={"method": str})
    check(
        not d.isna().any().any() and not d[["wrong", "mask_errors"]].ne(0).any().any(),
        batch,
    )
    check(
        (d.select_dtypes(include="number").drop(columns="round") >= 0).all().all(),
        batch,
    )
    keys = ["trace", "method", "round"]
    lengths = {
        t: int(n)
        for t, z, n in (
            s.split() for s in (root / f"{cases}.txt").read_text().splitlines()
        )
    }
    expected = {
        (t, a, i): n
        for t, n in lengths.items()
        for a in arms
        for i in range(-1, int(repeats) + 1)
    }
    groups = d.groupby(keys)
    check(
        groups.size().to_dict() == expected and (groups.cumcount() == d.frame).all(),
        batch + " incomplete",
    )
    # Identical keys imply identical byte counts despite nondeterministic run order.
    wire = d.set_index(["trace", "round", "frame", "method"])[
        ["payload", "index", "control"]
    ].unstack()
    for family in [
        ["V", "incV"],
        ["00", "10"],
        ["01", "11"],
        ["DU", "inc", "sDU", "sparse", "idDU", "joint", "fullID", "final"],
    ]:
        base = None
        for a in family:
            if a not in arms:
                continue
            x = wire.xs(a, axis=1, level=1).copy()
            if a in ["idDU", "joint", "fullID", "final"]:
                x["payload"] *= 2
            if base is None:
                base = x
            check(x.equals(base), batch + " wire mismatch " + a)
    d["MB"] = (d.payload + d["index"] + d.control) / 1e6
    d["staged_MB"] = 2 * int(copies) * (d.payload + d["index"]) / 1e6
    d["same"] = d.phase == "same"
    d["updates"] = d.phase == "update"
    d["builds"] = d.phase == "build"
    d["frames"] = 1
    d["batch"] = batch
    d["model"] = model
    labels = ["batch", "model", "trace", "method"]
    timed = d[d["round"] > 0]
    totals = timed.groupby(labels + ["round"])[
        [
            "frames",
            "same",
            "updates",
            "builds",
            "ms",
            "raster",
            "build",
            "query",
            "payload",
            "index",
            "control",
            "MB",
            "staged_MB",
        ]
    ].sum()
    stage = (
        d[d["round"] == -1]
        .groupby(labels)[
            ["pack", "d2h", "h2d", "decode", "merge"]
            + (["seed_ms"] if "seed_ms" in d else [])
        ]
        .sum()
    )
    audit = d[d["round"] == 0].groupby(labels)[["clusters", "fragments"]].sum()
    summary = totals.groupby(level=labels).median().join(stage).join(audit)
    summary["verified"] = d.groupby(labels).size()
    pairs = []
    for t in lengths:
        block = totals.xs(t, level="trace").droplevel(["batch", "model"])
        ms = block.ms.unstack("method")
        traffic = block.MB.unstack("method")
        target = arms[-1]
        for a in arms[:-1]:
            diff = ms[a] - ms[target]
            pairs.append(
                [
                    batch,
                    model,
                    t,
                    target,
                    a,
                    len(diff),
                    int((diff > 0).sum()),
                    diff.min(),
                    diff.median(),
                    diff.max(),
                    (100 * diff / ms[a]).median(),
                    (100 * (1 - traffic[target] / traffic[a])).median(),
                ]
            )
    return (
        totals.reset_index(),
        summary.reset_index(),
        pd.DataFrame(
            pairs,
            columns=[
                "batch",
                "model",
                "trace",
                "target",
                "base",
                "repeats",
                "wins",
                "min_saved_ms",
                "median_saved_ms",
                "max_saved_ms",
                "saved_pct",
                "fewer_bytes_pct",
            ],
        ),
    )


def main(root, out):
    out.mkdir(exist_ok=True, parents=True)
    records = [
        batch_tables(root, line)
        for line in (root / "plan.txt").read_text().splitlines()
    ]
    rounds, summary, pairs = [pd.concat(v, ignore_index=True) for v in zip(*records)]
    x = (
        rounds[rounds.method.isin(["V", "incV", "fullID", "final"])]
        .pivot(
            index=["batch", "model", "trace", "round"], columns="method", values="ms"
        )
        .dropna()
    )
    if "final" in x:
        x["compute_ms"] = x.V - x.incV
        x["communication_ms"] = x.V - x.fullID
        x["joint_ms"] = x.V - x.final
        x["interaction_ms"] = x.joint_ms - x.compute_ms - x.communication_ms
        x.reset_index().to_csv(out / "factorial.csv", index=False, float_format="%.6f")
    for name, table in zip(["rounds", "summary", "pairs"], [rounds, summary, pairs]):
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    print(
        "Validated", summary.verified.sum(), "frame outputs in", len(records), "batches"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
