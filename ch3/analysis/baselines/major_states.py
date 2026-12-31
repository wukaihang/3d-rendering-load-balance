"""Audit features and frozen, per-magnification dwell-time model (no GPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import numpy as np
import pandas as pd
from major_stats import load, save

METHODS = ["V", "final", "list", "sorted"]
KEYS = ["trace", "frame"]
HOLDOUT = [1, 3, 6, 9, 18, 30, 90]


def features(a, m, tiles, q=None):
    """Report remote wire opportunities separately from all-GPU candidate opportunities."""
    part = a[a.method.eq("final")]
    n = part.gpu.max() + 1
    assert n == 4 and not part.duplicated(KEYS + ["gpu"]).any()
    assert part.groupby(KEYS).size().eq(n).all()
    g = part.groupby(KEYS).sum(numeric_only=True)
    remote = part[part.gpu > 0].groupby(KEYS).sum(numeric_only=True)
    z = pd.DataFrame(index=g.index)
    z["cards"] = n
    z["rho_lost"] = g.lost / (m * n)
    z["rho_d"] = g.dirty / (n * tiles)
    z["rho_delta"] = remote.changed / ((n - 1) * m)
    z["rho_o"] = remote.live / ((n - 1) * m)
    z["D"] = g.directory / ((n - 1) * (m // 32))
    # In the V arm GPU 0 contains the final image after direct composition.
    root = a[a.method.eq("V") & a.gpu.eq(0)].set_index(KEYS)
    if not root.empty:
        z["overlap"] = g.live / root.live.replace(0, np.nan)
        assert z.overlap.dropna().between(1, n).all()
    z["clusters"] = g.clusters
    z["fragments"] = g.fragments
    if q is not None:
        assert not q.duplicated(KEYS + ["gpu"]).any() and len(q) == len(part)
        assert q.errors.eq(0).all() and (q.Q <= q.F).all() and (q.active <= q.Q).all()
        assert (q.admitted <= q.eligible).all() and (q.eligible <= q.F).all()
        assert (
            q.set_index(KEYS + ["gpu"])
            .index.sort_values()
            .equals(part.set_index(KEYS + ["gpu"]).index.sort_values())
        )
        x = q.groupby(KEYS).sum(numeric_only=True)
        for col in ["F", "active", "Q", "exhausted", "eligible", "admitted"]:
            z[col] = x[col]
        z["F_per_pixel"] = x.F / (m * n)
        z["F_per_active"] = x.F / x.active.replace(0, np.nan)
        z["rho_a"] = x.admitted / x.eligible.replace(0, np.nan)
        z["Q_F"] = x.Q / x.F.replace(0, np.nan)
        z["no_hit"] = x.exhausted / x.active.replace(0, np.nan)
        z["Q_busiest"] = q.groupby(KEYS).Q.max()
        z["F_busiest"] = q.groupby(KEYS).F.max()
        z["max_depth"] = q.groupby(KEYS).max_depth.max()
        z["max_bytes"] = q.groupby(KEYS).bytes.max()
    return z


def audit(folder, tag, out):
    info = next(
        k.split()
        for k in (folder / "plan.txt").read_text().splitlines()
        if k.split()[0] == tag
    )
    d, a, t = load(folder, tag, int(info[2]), int(info[3]), info[4:])
    w, h = (3840, 2160) if tag == "uhd" else (1920, 1080)
    q = pd.read_csv(folder / (tag + ".queries.csv"))
    z = features(a, w * h, ((w + 31) // 32) * ((h + 31) // 32), q)
    actions = d[
        (d.method == "final") & (d["round"] == 0) & d.phase.ne("same")
    ].set_index(KEYS)
    z = z.join(
        actions[["view", "zoom", "az", "el", "fraction", "hidden"]], validate="1:1"
    )
    assert not z.view.isna().any()
    z["L"] = z.groupby(level=0).view.transform("size") / z.groupby(
        level=0
    ).view.transform("sum")
    z.loc[z.view, ["rho_lost", "rho_d", "rho_a"]] = np.nan
    save(z.reset_index(), out / (tag + "_features.csv"))
    prof = pd.read_csv(folder / (tag + ".profile.csv"))
    assert not prof.duplicated(KEYS + ["method", "gpu"]).any()
    assert len(prof) == len(z) * 4 * 2
    assert set(prof.method) == {"list", "sorted"}
    prof = prof.groupby(KEYS + ["method"])[["build_ms", "sort_ms", "query_ms"]].max()
    sizes = []
    for trace, g in z.groupby(level=0):
        for kind, b in [("all", g), ("new", g[g.view]), ("update", g[~g.view])]:
            if b.empty:
                continue
            row = b.mean(numeric_only=True).to_dict()
            row.update(
                trace=trace,
                phase=kind,
                frames=len(b),
                Q_p05=b.Q.quantile(0.05),
                Q_p50=b.Q.median(),
                Q_p95=b.Q.quantile(0.95),
                Q_max=b.Q.max(),
                Q_fraction=b.Q.sum() / b.F.sum(),
                rho_a_weighted=(
                    b.admitted.sum() / b.eligible.sum()
                    if kind == "update" and b.eligible.sum()
                    else np.nan
                ),
                F_per_active_weighted=b.F.sum() / b.active.sum(),
                max_depth=b.max_depth.max(),
                max_bytes=b.max_bytes.max(),
            )
            for method in ["list", "sorted"]:
                mr = prof.xs(method, level="method").loc[b.index]
                row[method + "_query"] = mr.query_ms.mean()
                if kind == "new":
                    row[method + "_build"] = mr.build_ms.mean()
                    row[method + "_sort"] = mr.sort_ms.mean()
            sizes.append(row)
    save(pd.DataFrame(sizes), out / (tag + "_groups.csv"))


def historical(out):
    base = Path(R("results/baselines/revision"))
    parts = []
    for key in [
        "regis",
        "dgm",
        "balance",
        "row",
        "layer",
        "dwell",
        "parallel/parallel",
    ]:
        a = pd.read_csv(base / (key + ".audit.gz"))
        z = features(a, 1920 * 1080, 34 * 60)
        d = pd.read_csv(base / (key + ".csv.gz"))
        final = d[
            (d.method == "final") & (d["round"] == 0) & d.phase.ne("same")
        ].set_index(KEYS)
        z = z.join(final[["phase"]], validate="1:1")
        assert z.phase.notna().all()
        z.loc[z.phase.ne("update"), ["rho_lost", "rho_d"]] = np.nan
        if key == "balance":
            admissions = pd.read_csv(base / "admissions.csv").set_index(KEYS)
            z["rho_a"] = admissions.admitted / admissions.eligible.replace(0, np.nan)
        parts.append(z.reset_index().assign(batch=key))
    save(pd.concat(parts), out / "historical_features.csv")
    raw = pd.read_csv(base / "parallel/parallel.csv.gz")
    for zoom in [1, 4]:
        print("historical", zoom)
        for method in ["final", "list"]:
            a = raw[raw["round"].gt(0) & raw.method.eq(method)]
            b = a[a.trace.eq(f"z{zoom}d1")].groupby("round").ms.mean().median()
            u = (
                a[a.trace.eq(f"z{zoom}d180") & a.frame.mod(180).ne(0)]
                .groupby("round")
                .ms.mean()
                .median()
            )
            print(method, b, u)
            if method == "final":
                bw, uw = b, u
            else:
                print(
                    "cross",
                    1 + (b - bw) / (uw - u)
                    if uw > u and b > bw
                    else "no amortization crossing",
                )


def fit(summary, out):
    """B uses all frames at L=1. U uses only non-view frames at L=180."""
    s = pd.read_csv(summary).set_index(["trace", "method"])
    params = []
    for zoom in (1, 4):
        for m in METHODS:
            b = s.loc[(f"z{zoom}d1", m), "B"]
            u = s.loc[(f"z{zoom}d180", m), "U"]
            params.append(dict(zoom=zoom, method=m, B=b, U=u))
    par = pd.DataFrame(params)
    rows = []
    for zoom, g in par.groupby("zoom"):
        g = g.set_index("method")
        for m in METHODS:
            db = g.B[m] - g.B.final
            du = g.U.final - g.U[m]
            cross = 1 + db / du if du != 0 else np.nan
            rows.append(
                dict(
                    zoom=zoom,
                    method=m,
                    B=g.B[m],
                    U=g.U[m],
                    delta_B=db,
                    delta_U=du,
                    L_star=cross if cross >= 1 else np.nan,
                )
            )
    save(pd.DataFrame(rows), out / "training.csv")
    pred = []
    for zoom in [1, 4]:
        g = par[par.zoom.eq(zoom)].set_index("method")
        for dwell in HOLDOUT:
            prediction = (g.B + (dwell - 1) * g.U) * 180 / dwell
            pred.append(
                dict(
                    trace=f"h{zoom}d{dwell}",
                    L=dwell,
                    zoom=zoom,
                    choice=prediction.idxmin(),
                    **prediction.to_dict(),
                )
            )
    save(pd.DataFrame(pred), out / "forecast.csv")


def validate(summary, forecast, out):
    pred = pd.read_csv(forecast).set_index("trace")
    s = pd.read_csv(summary)
    truth = s.pivot(index="trace", columns="method", values="total")
    assert set(truth.index) == set(pred.index) and set(truth.columns) == set(METHODS)
    truth = truth.loc[pred.index, METHODS]
    assert truth.gt(0).all().all()
    pred["observed"] = truth.idxmin(axis=1)
    pred["hit"] = pred.choice.eq(pred.observed)
    pred["excess_pct"] = 100 * (
        truth.apply(lambda r: r[pred.at[r.name, "choice"]], axis=1) / truth.min(axis=1)
        - 1
    )
    for m in METHODS:
        pred[m + "_actual"] = truth[m]
        pred[m + "_ape"] = 100 * (pred[m] / truth[m] - 1).abs()
        if m != "final":
            pred[m + "_pair_hit"] = (pred[m] < pred.final) == (truth[m] < truth.final)
    save(pred.reset_index(), out / "validation.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["historical", "fit", "validate", "audit"])
    ap.add_argument("--folder", type=Path, default=Path(R("results/baselines/major")))
    ap.add_argument("--tag", default="parallel")
    ap.add_argument(
        "--out", type=Path, default=Path(R("results/baselines/major/derived/state"))
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.task == "historical":
        historical(a.out)
    if a.task == "audit":
        audit(a.folder, a.tag, a.out)
    if a.task == "fit":
        fit(a.folder / "derived/m2/summary.csv", a.out)
    if a.task == "validate":
        validate(
            a.folder / "derived/m5/summary.csv", a.folder / "m5/forecast.csv", a.out
        )
