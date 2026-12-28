"""Recompute paired runs, never join repeats across experiments. No GPU required."""

import argparse
from pathlib import Path
import pandas as pd


def load(folder, tag, cards, rounds, arms):
    cases = pd.read_csv(
        folder / (tag + ".cases.txt"), sep=r"\s+", names=["trace", "zoom", "length"]
    ).set_index("trace")
    timeline = pd.read_csv(
        folder / (tag + ".trace.csv"),
        header=None,
        usecols=[0, 2, 5, 6, 7, 9, 10],
        keep_default_na=False,
    )
    timeline.columns = ["trace", "frame", "event", "az", "el", "fraction", "hidden"]
    timeline = timeline[timeline.trace.isin(cases.index)]
    d = pd.read_csv(folder / (tag + ".csv.gz"))
    assert not d[["wrong", "mask_errors"]].to_numpy().any()
    assert set(d.method) == set(arms)
    assert set(d.trace) == set(cases.index)
    assert set(d["round"]) == set(range(-1, rounds + 1))
    keys = ["trace", "method", "round"]
    g = d.groupby(keys, sort=False)
    assert d.frame.eq(g.cumcount()).all()
    assert d.frame.lt(d.trace.map(cases.length)).all()
    assert len(d) == cases.length.sum() * (rounds + 2) * len(arms)
    d = d.merge(timeline, how="left", on=["trace", "frame"], validate="many_to_one")
    assert not d.event.isna().any()
    d["wire"] = d.payload + d["index"] + d.control
    d["view"] = d.event.isin(["new_view", "anchor"]) | d.frame.eq(0)
    d["zoom"] = d.trace.map(cases.zoom)
    audited = pd.read_csv(folder / (tag + ".audit.gz"))
    idx = ["trace", "method", "frame"]
    expected = d.loc[(d["round"] == 0) & d.phase.ne("same")].set_index(idx).index
    assert not audited.duplicated(idx + ["gpu"]).any()
    assert audited.gpu.between(0, cards - 1).all()
    assert audited.groupby(idx).size().reindex(expected).eq(cards).all()
    assert len(audited) == cards * len(expected)
    # Check every frame of every repetition, not just totals.
    families = [
        [
            "dense",
            "sparse",
            "K11",
            "joint",
            "final",
            "list",
            "listH",
            "sorted",
            "sortedH",
            "fullID",
            "DU",
            "top2",
            "top4",
            "top4H",
            "top4C",
            "top4HC",
            "finalC",
        ],
        ["incV", "V", "direct", "matched"],
    ]
    for family in families:
        a = d[d.method.isin(family)].copy()
        if a.method.nunique() < 2:
            continue
        a.loc[
            a.method.isin(
                [
                    "joint",
                    "final",
                    "list",
                    "listH",
                    "sorted",
                    "sortedH",
                    "fullID",
                    "top2",
                    "top4",
                    "top4H",
                    "top4C",
                    "top4HC",
                    "finalC",
                ]
            ),
            "payload",
        ] *= 2
        for col in ["payload", "index", "control"]:
            x = a.pivot(index=["trace", "round", "frame"], columns="method", values=col)
            assert x.eq(x.iloc[:, 0], axis=0).all().all(), (tag, col)
    t = d[d["round"] > 0].copy()
    t["first"] = t.ms.where(t.frame == 0)
    t["B"] = t.ms.where(t.view)
    t["U"] = t.ms.where(~t.view & t.phase.ne("same"))
    t["update_ms"] = t.U
    t["update_ratio"] = (~t.view & t.phase.ne("same")).astype(float)
    t["same"] = t.phase.eq("same")
    totals = t.groupby(keys).agg(
        total=("ms", "sum"),
        first=("first", "mean"),
        B=("B", "mean"),
        U=("U", "mean"),
        p50=("ms", "median"),
        p95=("ms", lambda s: s.quantile(0.95)),
        peak=("ms", "max"),
        wire=("wire", "sum"),
        payload=("payload", "sum"),
        frames=("frame", "size"),
        n_view=("view", "sum"),
        n_same=("same", "sum"),
        n_update=("U", "count"),
        zoom=("zoom", "first"),
    )
    assert (totals.n_view + totals.n_same + totals.n_update == totals.frames).all()
    wall = pd.read_csv(
        folder / (tag + ".wall"), names=["trace", "round", "method", "wall"]
    ).set_index(keys)
    assert wall.index.sort_values().equals(totals.index.sort_values())
    totals = totals.join(wall, validate="1:1")
    assert (totals[["wall", "total"]] > 0).all().all()
    return d, audited, totals.reset_index()


def differences(t):
    summaries = []
    pairs = []
    for (batch, name), g in t.groupby(["batch", "trace"]):
        for metric in ["total", "wall", "p95"]:
            v = g.pivot(index="round", columns="method", values=metric)
            for i, left in enumerate(v.columns):
                for right in v.columns:
                    if left == right:
                        continue
                    delta = v[left] - v[right]
                    savings = 100 * delta / v[left]
                    summaries.append(
                        dict(
                            batch=batch,
                            trace=name,
                            metric=metric,
                            baseline=left,
                            method=right,
                            n=len(v),
                            median_ms=delta.median(),
                            mean_ms=delta.mean(),
                            saved_pct=savings.median(),
                            min_ms=delta.min(),
                            q25_ms=delta.quantile(0.25),
                            q75_ms=delta.quantile(0.75),
                            max_ms=delta.max(),
                            wins=(delta > 0).sum(),
                        )
                    )
                    if metric == "total":
                        for j, x in delta.items():
                            pairs.append((batch, name, left, right, j, x, savings[j]))
    return pd.DataFrame(summaries), pd.DataFrame(
        pairs,
        columns=[
            "batch",
            "trace",
            "baseline",
            "method",
            "round",
            "delta_ms",
            "saved_pct",
        ],
    )


def save(d, file):
    d.to_csv(file, index=False, float_format="%.10g")


def reduce(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    total = []
    checks = []
    for line in (folder / "plan.txt").read_text().splitlines():
        tag, model, cards, rounds, *arms = line.split()
        d, a, t = load(folder, tag, int(cards), int(rounds), arms)
        total.append(t.assign(batch=tag))
        checks.append(
            dict(
                batch=tag,
                frames=len(d),
                audit_gpu_frames=len(a),
                wrong=d.wrong.sum(),
                mask_errors=d.mask_errors.sum(),
            )
        )
    t = pd.concat(total, ignore_index=True)
    save(t, out / "rounds.csv")
    save(
        t.drop(columns="round")
        .groupby(["batch", "trace", "method"])
        .median()
        .reset_index(),
        out / "summary.csv",
    )
    s, p = differences(t)
    save(s, out / "pairs.csv")
    save(p, out / "differences.csv")
    save(pd.DataFrame(checks), out / "checks.csv")
    print(folder, sum(x["frames"] for x in checks), "verified output rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    reduce(args.folder, args.out or args.folder.parent / "derived" / args.folder.name)
