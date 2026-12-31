"""CPU checks for geometry- and screen-space decomposition. No CUDA dependencies."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import numpy as np
import pandas as pd
from major_stats import differences, save


def reduce(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    tag, model, ng, n, *arms = (folder / "plan.txt").read_text().split()
    assert int(ng) == 4 and model == "cells.bin" and int(n) == len(arms)
    cases = pd.read_csv(
        folder / (tag + ".cases.txt"), sep=r"\s+", names=["trace", "zoom", "length"]
    ).set_index("trace")
    d = pd.read_csv(folder / (tag + ".csv.gz"))
    a = pd.read_csv(folder / (tag + ".audit.gz"))
    w = pd.read_csv(
        folder / (tag + ".wall"), names=["trace", "round", "method", "wall"]
    )
    memory = pd.read_csv(folder / "memory.csv")
    keys = ["trace", "method", "round"]
    idx = ["trace", "method", "frame"]
    assert d.wrong.eq(0).all() and (d.ms > 0).all()
    assert len(d) == cases.length.sum() * (int(n) + 1) * len(arms)
    assert set(d.trace) == set(cases.index) and set(d.method) == set(arms)
    assert set(d["round"]) == set(range(int(n) + 1))
    assert (
        d.frame.eq(d.groupby(keys).cumcount()).all()
        and d.frame.lt(d.trace.map(cases.length)).all()
    )
    assert (
        d.groupby(idx)[
            [
                "phase",
                "payload",
                "index",
                "control",
                "host_control",
                "cut1",
                "cut2",
                "cut3",
            ]
        ]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    # Compacting the fixed viewport cannot change SL communication or work.
    for left, right in [("final", "slView"), ("single", "oneView")]:
        p = d[d.method == left].set_index(["trace", "frame", "round"])
        q = d[d.method == right].set_index(["trace", "frame", "round"])
        cols = ["index", "payload", "control", "phase"]
        pd.testing.assert_frame_equal(p[cols].sort_index(), q[cols].sort_index())
        cols = ["clusters", "cells", "fragments"]
        p = a[a.method == left].set_index(["trace", "frame", "gpu"])
        q = a[a.method == right].set_index(["trace", "frame", "gpu"])
        pd.testing.assert_frame_equal(p[cols].sort_index(), q[cols].sort_index())
    aframe = (
        a.groupby(idx)
        .agg(
            cells=("cells", "sum"),
            fragments=("fragments", "sum"),
            duplicates=("duplicate_cells_frame", "first"),
            duplicate_clusters=("duplicate_clusters_frame", "first"),
            n=("gpu", "size"),
        )
        .reset_index()
    )
    assert not a.duplicated(idx + ["gpu"]).any()
    assert len(aframe) == len(d[d["round"] == 0])
    single = ["single", "oneView"]
    assert np.array_equal(aframe.n, np.where(aframe.method.isin(single), 1, 4))
    assert a.gpu.between(0, 3).all() and a[a.method.isin(single)].gpu.eq(0).all()
    assert (
        a.groupby(idx)[["duplicate_cells_frame", "duplicate_clusters_frame"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert (aframe.cells >= aframe.duplicates).all()
    assert aframe[~aframe.method.str.startswith("sf")].duplicates.eq(0).all()
    assert a.clusters.le(a.tasks).all() and a.cells.le(a.clusters * 128).all()
    full = aframe[aframe.method.isin(["V", "fullID", "sfV", "sfFull"])]
    # For a full draw, disjoint rows never duplicate a pixel sample.
    assert full.groupby(["trace", "frame"]).fragments.nunique().eq(1).all()
    cuts = d.loc[d.method.str.startswith("sf"), ["cut1", "cut2", "cut3"]].to_numpy()
    assert (
        (cuts % 32 == 0).all()
        and (np.diff(cuts, axis=1) > 0).all()
        and (cuts > 0).all()
        and (cuts < 1080).all()
    )
    assert d.loc[d.phase == "migrate", "method"].eq("sfHist").all()
    assert d.loc[d.phase == "migrate", "frame"].eq(1).all()
    assert (
        memory.groupby("method").gpu.nunique().eq(memory.groupby("method").size()).all()
    )
    assert (
        set(memory.method) == set(arms)
        and (memory[["allocated", "requested"]] > 0).all().all()
    )
    assert len(memory) == 4 * len(arms) - 6
    cols = ["trace", "method"]
    percard = (
        a.groupby(cols + ["gpu"])[["tasks", "clusters", "cells", "fragments"]]
        .sum()
        .reset_index()
    )
    save(percard, out / "per_gpu.csv")
    stats = percard.groupby(cols).agg(
        peak=("cells", "max"),
        avg=("cells", "mean"),
        min_work=("cells", "min"),
        tasks=("tasks", "sum"),
        clusters=("clusters", "sum"),
        peak_frag=("fragments", "max"),
        avg_frag=("fragments", "mean"),
        active=("cells", lambda s: (s > 0).sum()),
    )
    stats["imbalance"] = stats.peak / stats.avg
    stats["imbalance_frag"] = stats.peak_frag / stats.avg_frag
    stats["busy_idle"] = stats.peak / stats.min_work.replace(0, np.nan)
    stats = stats.join(
        aframe.groupby(cols)[
            ["cells", "fragments", "duplicates", "duplicate_clusters"]
        ].sum()
    )
    stats["dup_fraction"] = stats.duplicates / stats.cells
    d["wire"] = d.payload + d["index"] + d.control
    d["cold"] = d.frame.eq(0) | d.phase.eq("migrate")
    d["B"] = d.ms.where(d.frame.eq(0))
    d["steady"] = d.ms.where(~d.cold)
    t = (
        d[d["round"] > 0]
        .groupby(keys)
        .agg(
            total=("ms", "sum"),
            p95=("ms", lambda s: s.quantile(0.95)),
            first=("B", "mean"),
            steady=("steady", "mean"),
            resets=("cold", "sum"),
            wire=("wire", "sum"),
            host_control=("host_control", "sum"),
            cut1=("cut1", "last"),
            cut2=("cut2", "last"),
            cut3=("cut3", "last"),
        )
    )
    assert w.set_index(keys).index.sort_values().equals(t.index.sort_values())
    t = t.join(w.set_index(keys), validate="1:1").reset_index().assign(batch=tag)
    assert (t[["total", "wall"]] > 0).all().all()
    save(t, out / "rounds.csv")
    m = (
        t.drop(columns=["batch", "round"])
        .groupby(cols)
        .median()
        .join(stats)
        .reset_index()
    )
    m = m.merge(
        memory.groupby("method")
        .agg(
            max_alloc=("allocated", "max"),
            sum_alloc=("allocated", "sum"),
            max_reserved=("requested", "max"),
            sum_reserved=("requested", "sum"),
        )
        .reset_index(),
        on="method",
    )
    save(m, out / "summary.csv")
    p, ds = differences(t)
    save(p, out / "pairs.csv")
    save(ds, out / "differences.csv")
    save(
        pd.DataFrame(
            [
                dict(
                    batch=tag,
                    frames=len(d),
                    audit_gpu_frames=len(a),
                    wrong=d.wrong.sum(),
                    mask_errors=0,
                )
            ]
        ),
        out / "checks.csv",
    )
    print(folder, len(d), "verified output rows,", len(a), "GPU-frame audits")
    for metric in ["total", "wall"]:
        print(
            m.pivot(index="trace", columns="method", values=metric)[arms]
            .round(2)
            .to_string()
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, nargs="?", default=Path(R("results/baselines/major/arch"))
    )
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    reduce(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name)
