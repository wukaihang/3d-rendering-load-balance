"""Recompute review tables from the original and new paired observations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R


import numpy as np
import pandas as pd

base = Path(R("results/baselines/coord"))
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(R("results/baselines/revision"))
N = 1920 * 1080
keys = ["trace", "method", "round"]
frames = []
cards = []
pairs = []
stages = []
events_by_frame = []
for batch in [
    "fresh",
    "cross",
    "regis",
    "dgm",
    "dwell",
    "row",
    "layer",
    "two",
    "one",
    "balance",
    "parallel",
    "tiles",
]:
    old = batch in ("fresh", "cross")
    path = base if old else root
    if batch in ["parallel", "tiles"]:
        path = root / batch
    data = pd.read_csv(path / f"{batch}.csv.gz")
    n = {"two": 2, "one": 1}.get(batch, 4)
    assert not data[["wrong", "mask_errors"]].any().any()
    assert not data.duplicated(keys + ["frame"]).any()
    assert set(data["round"]) == set(range(-1, 6))
    trace_root = base if batch in ("regis", "dgm") else path
    t = pd.read_csv(
        trace_root / "trace.csv",
        header=None,
        usecols=[0, 2, 5, 9, 10],
        keep_default_na=False,
    )
    t.columns = ["trace", "frame", "action", "cut", "hidden"]
    t = t[t.trace.isin(data.trace)]
    t["view"] = t.action.eq("new_view")
    t["back"] = ~t.view & t.groupby("trace").cut.diff().lt(-1e-7)
    t["switch"] = ~t.view & t.hidden.ne(t.hidden.shift())
    data = data.merge(t, on=["trace", "frame"], validate="many_to_one", how="left")
    assert data.action.notna().all()
    assert len(data) == len(t) * data.method.nunique() * 7
    print(batch, len(data))
    s = (
        data[data["round"] == -1]
        .groupby(keys[:2])[
            ["seed_ms", "raster", "pack", "d2h", "h2d", "decode", "merge"]
        ]
        .sum()
    )
    stages.append(s.assign(batch=batch).reset_index())
    a = data[data["round"] > 0].copy()
    if old:
        for event, idx in {
            "view": a.view,
            "back": a.back,
            "switch": a.switch,
            "advance": (~a.view & a.groupby(keys).cut.diff().gt(1e-7)),
        }.items():
            stats = (
                a[idx]
                .groupby(keys)
                .ms.agg(p50="median", p95=lambda x: x.quantile(0.95), peak="max")
            )
            events_by_frame.append(
                stats.groupby(level=[0, 1])
                .median()
                .assign(batch=batch, event=event)
                .reset_index()
            )
    a["bytes"] = a.payload + a["index"] + a.control
    for event in ["view", "back", "switch"]:
        a[event + "_ms"] = a.ms.where(a[event])
    a["edit_ms"] = a.ms.where(~a.view)
    a["first_ms"] = a.ms.where(a.frame == 0)
    a["move_ms"] = a.ms.where(a.view & a.frame.ne(0))
    a["pixels"] = a.payload / np.where(
        a.method.isin(["list", "tiles", "joint", "final", "copyID", "fullID"]), 4, 8
    )
    agg = a.groupby(keys).agg(
        total=("ms", "sum"),
        p50=("ms", "median"),
        p95=("ms", lambda x: x.quantile(0.95)),
        peak=("ms", "max"),
        first=("first_ms", "mean"),
        move=("move_ms", "mean"),
        edit=("edit_ms", "mean"),
        view=("view_ms", "mean"),
        back=("back_ms", "mean"),
        switch=("switch_ms", "mean"),
        bytes=("bytes", "sum"),
        pixels=("pixels", "sum"),
        idx=("index", "sum"),
        length=("frame", "size"),
    )
    agg["run_length"] = agg.pixels * 8 / agg.idx.replace(0, np.nan)
    if n > 1:
        agg["sent_ratio"] = agg.pixels / (N * (n - 1) * agg.length)
    if not old:
        wall = pd.read_csv(
            path / f"{batch}.wall", names=["trace", "round", "method", "wall"]
        )
        agg = agg.join(wall.set_index(keys), validate="1:1")
        assert agg.wall.gt(0).all()
        agg["fps"] = 1000 * agg.length / agg.wall
        d = pd.read_csv(path / f"{batch}.audit.gz")
        f = d[d.method == "final"].copy()
        assert len(f) == n * sum(
            (data["round"] == 0) & (data.method == "final") & (data.phase != "same")
        )
        assert not f.duplicated(["trace", "frame", "gpu"]).any()
        if n > 1:
            transmitted = (
                data[(data["round"] == 0) & (data.method == "final")]
                .groupby("trace")
                .payload.sum()
            )
            assert (
                f[f.gpu != 0].groupby("trace").changed.sum() * 4 == transmitted
            ).all()
        g = f.groupby(["trace", "gpu"]).agg(
            live=("live", "mean"),
            active=("groups", "mean"),
            change=("changed", "mean"),
            directory=("directory", "mean"),
            lost=("lost", "sum"),
            new_winners=("new_winners", "sum"),
            dirty=("dirty", "sum"),
            clusters=("clusters", "sum"),
            fragments=("fragments", "sum"),
            frames=("frame", "size"),
        )
        g.live /= N
        g.active *= 32 / N
        g.change /= N
        g.directory *= 32 / (N * max(n - 1, 1))
        cards.append(g.assign(batch=batch).reset_index())
        if batch == "dwell":
            print("CSR high water bytes", d.groupby("gpu").csr_bytes.max().to_list())
    if batch == "tiles":
        edit = d[
            d.method.isin(["tiles", "final"])
            & (d.frame % 60 != 0)
            & (d.trace != "moving")
        ]
        fields = [
            "dirty",
            "changed_tiles",
            "lost",
            "changed",
            "new_clusters",
            "overlap",
            "clusters",
            "fragments",
        ]
        m = edit.groupby(["trace", "method"])[fields].sum()
        m["overmark"] = (1 - m.changed_tiles / m.dirty).where(
            m.index.get_level_values("method") == "tiles"
        )
        m.to_csv(root / "tile_counts.csv")
        assert (
            m.xs("tiles", level=1).dirty >= m.xs("tiles", level=1).changed_tiles
        ).all()
        assert (
            m.xs("tiles", level=1).changed_tiles == m.xs("final", level=1).changed_tiles
        ).all()
        assert (m.overlap <= m.new_clusters).all()
    frames.append(agg.reset_index().assign(batch=batch))
    for metric in ["total", "p95", "wall"]:
        if metric not in agg:
            continue
        pivot = agg[metric].unstack("method")
        for left, right in [(x, "final") for x in pivot if x != "final"] + [
            ("dense", "sparse"),
            ("sparse", "joint"),
            ("matched", "sparse"),
        ]:
            if left not in pivot or right not in pivot:
                continue
            for name, b in pivot.groupby(level=0):
                diff = b[left] - b[right]
                pairs.append(
                    [
                        batch,
                        name,
                        metric,
                        left,
                        right,
                        diff.median(),
                        100 * (diff / b[left]).median(),
                        diff.min(),
                        diff.max(),
                        (diff > 0).sum(),
                    ]
                )


def save(df, name):
    df.to_csv(root / (name + ".csv"), float_format="%.8g", index=False)


r = pd.concat(frames)
save(r, "rounds")
save(pd.concat(events_by_frame), "event_latency")
save(
    r.groupby(["batch", "trace", "method"])
    .median(numeric_only=True)
    .reset_index()
    .drop(columns="round"),
    "summary",
)
save(pd.concat(cards), "per_gpu")
save(pd.concat(stages), "stages")
save(
    pd.DataFrame(
        pairs,
        columns=[
            "batch",
            "trace",
            "metric",
            "baseline",
            "method",
            "saved_ms",
            "saved_pct",
            "min_ms",
            "max_ms",
            "wins",
        ],
    ),
    "pairs",
)
sc = r[r.batch.isin(["one", "two", "row"])].copy()
sc["n"] = sc.batch.map({"one": 1, "two": 2, "row": 4})
sc["reference"] = sc.method.replace({"incV": "final"})
sc = sc.merge(
    sc[sc.n == 1][["trace", "reference", "round", "total"]],
    on=["trace", "reference", "round"],
    suffixes=("", "_one"),
    validate="m:1",
)
sc["speedup"] = sc.total_one / sc.total
sc["efficiency"] = sc.speedup / sc.n
save(
    sc.groupby(["method", "trace", "n"])[["speedup", "efficiency"]]
    .median()
    .reset_index(),
    "scaling",
)

# Pool six rotations, including static frames (zero work, unchanged eligibility).
ad = pd.read_csv(root / "admissions.csv")
assert len(ad) == 42 * 59 and not ad.duplicated(["trace", "frame"]).any()
assert (ad.admitted <= ad.eligible).all()


def group(trace):
    return trace.str.rsplit("_", n=1).str[0]


totals = ad.groupby(group(ad.trace))[["eligible", "admitted"]].sum()
gpu = pd.concat(cards).query("batch=='balance'")
events = gpu.groupby(group(gpu.trace))[["lost", "dirty", "clusters", "fragments"]].sum()
events["lost_pct"] = 100 * events.lost / (6 * 59 * N * 4)
events["dirty_pct"] = 100 * events.dirty / (6 * 59 * 2040 * 4)
events["admission_pct"] = 100 * totals.admitted / totals.eligible
z = r[r.batch == "balance"]
work = z.groupby([group(z.trace), "round", "method"]).total.sum().unstack()
events["saved_pct"] = (100 * (1 - work.final / work.V)).groupby(level=0).median()
save(events.reset_index(), "rotations")

# Compare the tail after rotating the camera with the identical tail after cold start.
folder = root / "tiles"
tail = []
for name, first in [("tiles", 120), ("cold", 1)]:
    w = pd.read_csv(folder / f"{name}.csv.gz")
    assert not w[["wrong", "mask_errors"]].any().any()
    w = w[(w.method == "final") & (w.frame >= first) & w.trace.isin(["moving", "cold"])]
    assert len(w) == 7 * 120
    u = pd.read_csv(folder / f"{name}.audit.gz")
    u = u[
        (u.method == "final")
        & (u.frame >= first)
        & u.trace.isin(["moving", "cold"])
        & (u.gpu == 0)
    ]
    work = w[w["round"] > 0].groupby("round").ms.sum()
    traffic = w[w["round"] == 1][["payload", "index"]].to_numpy()
    if name == "tiles":
        before = traffic
    else:
        assert np.array_equal(before, traffic)
    tail.append(
        [
            name,
            u.directory.mean() * 32 / (3 * N),
            w[w["round"] == -1]["merge"].sum(),
            work.median(),
            work.min(),
            work.max(),
        ]
    )
save(
    pd.DataFrame(tail, columns=["batch", "directory", "merge", "total", "min", "max"]),
    "history",
)
rev = r[(r.batch == "tiles") & r.trace.str.startswith("reverse")]
w = rev.groupby([group(rev.trace), "round", "method"]).total.sum().unstack()
w["saved_pct"] = 100 * (1 - w.final / w.V)
save(w.groupby(level=0).median().reset_index(), "reverse")
