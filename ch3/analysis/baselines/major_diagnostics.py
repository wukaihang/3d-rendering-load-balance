"""Audit denominators, pressure tests, and supplementary experiment measures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse, re
import numpy as np
import pandas as pd
from major_stats import save


def boundary(root, out):
    summary = []
    for tag, n in [("m7", 120), ("near", 60)]:
        path = root / tag
        a = pd.read_csv(path / "stress.csv")
        assert len(a) == 7 * n and a["case"].nunique() == n
        assert a.step.eq(a.groupby("case").cumcount()).all()
        assert (
            a[
                [
                    "cull_error",
                    "keep_error",
                    "local_error",
                    "cache_error",
                    "global_error",
                    "lost_valid",
                ]
            ]
            .eq(0)
            .all()
            .all()
        )
        assert (
            a.invalid.le(a.old).all()
            and a.required.le(a.eligible).all()
            and a.eligible.le(a.samples).all()
        )
        if tag == "near":
            assert (
                a.near_eligible.le(a.near_samples).all()
                and a.near_old.le(a.near_samples).all()
            )
            assert a.loc[a.projection.eq(3), "near_samples"].sum() == 0
        assert (
            "determinant_rejected=576 accepted=612 wrong=0"
            in (path / "stress.log").read_text()
        )
        for projection, g in list(a.groupby("projection")) + [("all", a)]:
            row = dict(
                batch=tag,
                projection=projection,
                configurations=g["case"].nunique(),
                frames=len(g),
                empty=(g.groupby("case").eligible.sum() == 0).sum(),
                both=(g.step.eq(3) & g.invalid.gt(0) & g.admitted.gt(0)).sum(),
            )
            row.update(g.iloc[:, 6:].sum().to_dict())
            summary.append(row)
    save(pd.DataFrame(summary), out / "boundary.csv")


def latency(out):
    rows = []
    for tag in ["fresh", "cross"]:
        d = pd.read_csv(R("results/baselines/coord") / (tag + ".csv.gz"))
        pairs = (
            d[d["round"].gt(0)]
            .groupby(["trace", "round", "method"])
            .ms.quantile(0.95)
            .unstack()
        )
        for (trace, k), v in pairs.iterrows():
            rows.append(
                dict(
                    batch=tag,
                    trace=trace,
                    round=k,
                    incV_us=v.incV * 1000,
                    final_us=v.final * 1000,
                    increase_us=(v.final - v.incV) * 1000,
                )
            )
    save(pd.DataFrame(rows), out / "latency.csv")


def sensitivity(root, out):
    ds = []
    for line in (root / "sens/plan.txt").read_text().splitlines():
        tag = line.split()[0]
        tile, cl = map(int, re.fullmatch(r"t([0-9]+)c([0-9]+)", tag).groups())
        a = pd.read_csv(root / "sens" / (tag + ".audit.gz"))
        prof = pd.read_csv(root / "sens" / (tag + ".csv.gz"))
        prof = (
            prof[(prof["round"] == -1) & (prof.method == "final")]
            .groupby("trace")[["seed_ms", "raster"]]
            .sum()
        )
        for trace, b in a[a.method.eq("final")].groupby("trace"):
            updates = b[b.frame > 0]
            count = ((1920 + tile - 1) // tile) * ((1080 + tile - 1) // tile)
            assert len(updates) == 4 * 59 and updates.dirty.le(count).all()
            ds.append(
                dict(
                    batch=tag,
                    trace=trace,
                    tile=tile,
                    cluster=cl,
                    dirty=updates.dirty.sum(),
                    tile_fraction=updates.dirty.mean() / count,
                    clusters=b.clusters.sum(),
                    fragments=b.fragments.sum(),
                    inspected_cell_slots=b.clusters.sum() * cl,
                    lost=updates.lost.sum(),
                    seed_ms=prof.loc[trace, "seed_ms"],
                    raster_ms=prof.loc[trace, "raster"],
                )
            )
    s = pd.read_csv(out / "sens/summary.csv").pivot(
        index=["batch", "trace"], columns="method", values="total"
    )
    w = pd.read_csv(out / "sens/summary.csv").pivot(
        index=["batch", "trace"], columns="method", values="wire"
    )
    assert w.groupby("trace").nunique().eq(1).all().all()
    g = pd.DataFrame(ds).join(s, on=["batch", "trace"], validate="1:1")
    assert len(g) == 21 and g.groupby("trace").lost.nunique().eq(1).all()
    save(g, out / "sens/factors.csv")
    print(
        g[g.trace.eq("high")][
            [
                "batch",
                "dirty",
                "tile_fraction",
                "clusters",
                "raster_ms",
                "seed_ms",
                "final",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def bounded(root, out):
    f = root / "top"
    d = pd.read_csv(f / "prefix.csv.gz")
    assert (
        d.errors.eq(0).all()
        and (d.recovered <= d.missing).all()
        and d.missing.le(d.overflow).all()
    )
    assert (
        len(d) == 360 * 10 * 4 * 2
        and not d.duplicated(["trace", "frame", "gpu", "method"]).any()
    )
    assert (
        (d.groupby(["trace", "frame", "gpu"])[["F", "active"]].nunique() == 1)
        .all()
        .all()
    )
    assert (d[d.method.eq("top2")].bytes == (26 * 2073600 + 2073600 // 8)).all()
    assert (d[d.method.eq("top4")].bytes == (52 * 2073600 + 2073600 // 8)).all()
    for col in ["missing", "overflow"]:
        v = d.pivot(index=["trace", "frame", "gpu"], columns="method", values=col)
        assert v.top4.le(v.top2).all()
    a = pd.read_csv(f / "parallel.audit.gz")
    a = a[a.method.isin(["top2", "top4"])]
    keys = ["trace", "method", "frame", "gpu"]
    d = d.merge(
        a[keys + ["live", "dirty", "clusters", "fragments"]], on=keys, validate="1:1"
    )
    assert d.live.eq(d.recovered + d.hit).all()
    assert d.missing.le(d.dirty * 1024).all()
    b = d.groupby(["trace", "method"]).agg(
        F=("F", "sum"),
        active=("active", "sum"),
        overflow=("overflow", "sum"),
        missing=("missing", "sum"),
        recovered=("recovered", "sum"),
        hit=("hit", "sum"),
        live=("live", "sum"),
        retained=("retained", "sum"),
        bytes=("bytes", "max"),
        dirty=("dirty", "sum"),
        fallback_clusters=("clusters", "sum"),
        fallback_fragments=("fragments", "sum"),
    )
    b["miss_active"] = b.missing / b.active
    b["hit_live"] = b.hit / b.live
    b["overflow_active"] = b.overflow / b.active
    b["restored_live"] = b.recovered / b.live
    b["dirty_fraction"] = b.dirty / (360 * 4 * 60 * 34)
    save(b.reset_index(), out / "top/coverage.csv")
    print(
        pd.read_csv(out / "top/summary.csv")
        .pivot(index="trace", columns="method", values="total")
        .round(2)
        .to_string()
    )


def isolate(root, out):
    f = root / "isolate"
    t = pd.read_csv(f / "controlled.trace.csv", header=None)
    t = t[[0, 2, 9]]
    t.columns = ["trace", "frame", "fraction"]
    a = pd.read_csv(f / "controlled.audit.gz").merge(
        t, on=["trace", "frame"], validate="m:1"
    )
    s = pd.read_csv(out / "isolate/summary.csv")
    p = pd.read_csv(out / "isolate/pairs.csv")
    a["camera"] = a.trace.str.split("p").str[0]
    idx = ["camera", "fraction", "gpu", "method"]
    assert a.groupby(idx).size().eq(3).all()
    full = a[a.method.isin(["V", "fullID"])]
    assert (
        full.groupby(idx)[["live", "clusters", "fragments", "groups"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert (
        a[a.method == "final"]
        .groupby(idx)[["live", "groups"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    # First frame contains all potentially live groups, so directory work is constant throughout each trace.
    root0 = a[(a.method == "final") & (a.gpu == 0)]
    assert root0.groupby("camera").directory.nunique().eq(1).all()
    v = a[(a.method == "V") & (a.gpu == 0)].set_index(["trace", "frame"]).live
    rows = []
    for trace, g in a[a.method == "final"].groupby("trace"):
        m = g[g.gpu > 0]
        y = s[s.trace == trace].set_index("method")
        pairs = p[(p.metric == "total") & (p.trace == trace)].set_index(
            ["baseline", "method"]
        )
        z = dict(
            trace=trace,
            step=int(trace.split("p")[-1]),
            camera=trace.split("p")[0],
            rho_delta=m.changed.mean() / 2073600,
            rho_o=m.live.mean() / 2073600,
            D=g.directory.sum() / (120 * 3 * 64800),
            overlap=(
                g.groupby("frame").live.sum() / v.loc[trace].replace(0, np.nan)
            ).mean(),
            nonempty_MB=y.loc["V", "wire"] / 1e6,
            delta_MB=y.loc["final", "wire"] / 1e6,
            full_saved=pairs.loc[("V", "fullID"), "saved_pct"],
            inc_saved=pairs.loc[("incV", "final"), "saved_pct"],
            full_delta=pairs.loc[("V", "fullID"), "median_ms"],
            inc_delta=pairs.loc[("incV", "final"), "median_ms"],
            **y.total.to_dict(),
        )
        rows.append(z)
    result = pd.DataFrame(rows).sort_values(["camera", "step"])
    assert (
        result.groupby("camera")[["rho_o", "D", "overlap", "nonempty_MB"]]
        .agg(lambda v: v.max() - v.min())
        .lt(1e-10)
        .all()
        .all()
    )
    save(result, out / "isolate/factors.csv")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(R("results/baselines/major")))
    p.add_argument("--out", type=Path)
    opt = p.parse_args()
    o = opt.out or opt.root / "derived"
    o.mkdir(parents=True, exist_ok=True)
    boundary(opt.root, o)
    latency(o)
    sensitivity(opt.root, o)
    for folder, job in [("top", bounded), ("isolate", isolate)]:
        if (o / folder / "summary.csv").is_file():
            job(opt.root, o)
