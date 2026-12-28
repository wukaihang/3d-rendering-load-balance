"""Check the cost of the same rejection test for a full list and bounded prefix.

No access to validation data when fitting or exporting the extended forecast.
The four-method model and its original files remain unchanged.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from major_stats import save

ARMS = ["final", "finalC", "list", "sorted", "sortedH", "top4HC"]
INDEX = ["trace", "frame", "gpu"]
LENGTHS = (1, 2, 5, 10, 15, 30, 45, 90)


def verify(folder, out, tag):
    a = pd.read_csv(folder / (tag + ".audit.gz")).set_index(INDEX + ["method"])
    p = pd.read_csv(folder / "prefix.csv.gz").set_index(INDEX)
    s = pd.read_csv(folder / (tag + ".queries.csv")).set_index(INDEX).sort_index()
    h = pd.read_csv(folder / (tag + ".bounded.csv")).set_index(INDEX).sort_index()
    q = pd.read_csv(folder / (tag + ".profile.csv"))
    assert set(q.method) == {"sorted", "sortedH", "list"}
    assert not q.duplicated(INDEX + ["method"]).any()
    assert s.index.is_unique and p.index.is_unique and h.index.is_unique
    assert (
        len(s)
        == {"parallel": 10 * 360, "height": 32 * 180, "normals": 12 * 180}[tag] * 4
    )
    assert len(q) == len(s) * 3 and len(p) == len(s)
    assert set(a.index.get_level_values("method")) == set(ARMS)
    common = "F active exhausted max_depth eligible admitted errors".split()
    pd.testing.assert_frame_equal(s[common], h[common])
    assert (h.errors == 0).all() and (h.pruned <= h.exhausted).all()
    assert h.Q.eq(s.Q - h.saved).all() and h.Q.ge(h.active - h.pruned).all()
    assert (s.Q <= s.F).all() and (s.Q >= s.active).all()
    assert (h.saved >= h.pruned).all() and (p.errors == 0).all()
    assert (p.method == "top4HC").all() and (p.missing <= p.overflow).all()
    assert (p.recovered <= p.missing).all()
    assert p.bytes.eq(108086400 + 4 * 1920 * 1080).all()
    pd.testing.assert_frame_equal(p.sort_index()[["F", "active"]], s[["F", "active"]])
    for name in ARMS:
        b = a.xs(name, level="method").sort_index()
        assert b.index.equals(s.index)
        assert b.live.eq(s.active - s.exhausted).all()
        if name == "top4HC":
            assert (p.hit + p.recovered).sort_index().eq(b.live).all()
        if name in ["sorted", "sortedH"]:
            assert b.csr_bytes.eq(s.bytes if name == "sorted" else h.bytes).all()
    fields = "clusters fragments changed live directory dirty".split()
    pd.testing.assert_frame_equal(
        a.xs("final", level="method")[fields].sort_index(),
        a.xs("finalC", level="method")[fields].sort_index(),
    )
    x = h.assign(Q_base=s.Q)
    if tag == "normals":
        # Candidates are generated before eligibility evaluation. Every card
        # must have exactly the same projected work in all three modes.
        c = x.reset_index()
        c["camera"] = c.trace.str.extract(r"(\d+a\d+)$")[0]
        assert c.camera.notna().all()
        same = c.groupby(["camera", "gpu"])[["F", "active", "max_depth"]]
        assert same.size().eq(3 * 180).all() and same.nunique().eq(1).all().all()
        assert c[c.trace.str.startswith("open")][["pruned", "saved"]].eq(0).all().all()
    x = x.groupby(["trace", "frame"]).sum(numeric_only=True)
    # Use the view markers from the actual batch input.
    rows = pd.read_csv(folder / (tag + ".trace.csv"), header=None, usecols=[0, 2, 5])
    rows.columns = ["trace", "frame", "event"]
    rows = rows.set_index(["trace", "frame"])
    x = x.join(rows, validate="1:1")
    assert x.event.isin(["new_view", "edit"]).all()
    prof = q.groupby(["trace", "frame", "method"])[
        ["build_ms", "sort_ms", "query_ms"]
    ].max()
    for arm in ["sorted", "sortedH"]:
        temp = prof.xs(arm, level="method").add_prefix(arm + "_")
        x = x.join(temp, validate="1:1")
    assert not x.isna().any().any()
    save(x.reset_index(), out / "events.csv")
    records = []
    for tr, f in x.groupby(level="trace"):
        m = f.event.eq("new_view")
        d = f.loc[~m] if (~m).any() else f
        rec = {
            "trace": tr,
            "view_frames": m.sum(),
            "updates": (~m).sum(),
            "phase": "update" if (~m).any() else "new",
        }
        for k in [
            "F",
            "active",
            "exhausted",
            "pruned",
            "Q",
            "Q_base",
            "saved",
            "sorted_query_ms",
            "sortedH_query_ms",
        ]:
            rec[k] = d[k].mean()
        rec["Q_drop_pct"] = 100 * d.saved.sum() / d.Q_base.sum()
        rec["skip_pct"] = 100 * d.pruned.sum() / d.active.sum()
        for k in ["sorted_build_ms", "sortedH_build_ms"]:
            rec[k] = f.loc[m, k].mean()
        records.append(rec)
    save(pd.DataFrame(records), out / "work.csv")


def fit(out):
    m = pd.read_csv(out / "summary.csv").set_index(["trace", "method"])
    training = []
    predictions = []
    for zoom in [1, 4]:
        b = m.loc[f"z{zoom}d1", "B"].reindex(ARMS)
        u = m.loc[f"z{zoom}d180", "U"].reindex(ARMS)
        assert (b > 0).all() and (u > 0).all()
        for arm in ARMS:
            diff = u.final - u[arm]
            cross = 1 + (b[arm] - b.final) / diff if diff else np.nan
            training.append(
                dict(
                    zoom=zoom,
                    method=arm,
                    B=b[arm],
                    U=u[arm],
                    L_star=cross if cross >= 1 else np.nan,
                )
            )
        for label in ["a", "b"]:
            for length in LENGTHS:
                times = (b + (length - 1) * u) * 180 / length
                predictions.append(
                    dict(
                        trace=f"{label}{zoom}d{length}",
                        group=label,
                        zoom=zoom,
                        L=length,
                        choice=times.idxmin(),
                        **times.to_dict(),
                    )
                )
    save(pd.DataFrame(training), out / "training.csv")
    save(pd.DataFrame(predictions), out / "forecast.csv")
    print(pd.DataFrame(training).round(4).to_string(index=False))


def validate(out, forecast):
    pred = pd.read_csv(forecast).set_index("trace")
    m = pd.read_csv(out / "summary.csv")
    r = pd.read_csv(out / "rounds.csv")
    assert set(m.trace) == set(pred.index) and set(m.method) == set(ARMS)
    assert pred.index.is_unique and len(pred) == 32 and set(pred.L) == set(LENGTHS)
    assert r.groupby(["trace", "method"]).size().eq(6).all()
    for metric, suffix in [("total", ""), ("wall", "_wall")]:
        observed = m.pivot(index="trace", columns="method", values=metric).loc[
            pred.index, ARMS
        ]
        assert (observed > 0).all().all()
        pred["observed" + suffix] = observed.idxmin(axis=1)
        pred["hit" + suffix] = pred.choice.eq(pred["observed" + suffix])
        pred["excess_pct" + suffix] = 100 * (
            observed.apply(lambda z: z[pred.at[z.name, "choice"]], axis=1)
            / observed.min(axis=1)
            - 1
        )
        if suffix == "":
            for name in ARMS:
                pred[name + "_actual"] = observed[name]
                pred[name + "_ape"] = 100 * (pred[name] / observed[name] - 1).abs()
    save(pred.reset_index(), out / "validation.csv")
    print(
        "Six-method hit count",
        int(pred.hit.sum()),
        "of",
        len(pred),
        "maximum excess",
        pred.excess_pct.max(),
    )
    print(
        pred[["choice", "observed", "excess_pct", "observed_wall"]].round(3).to_string()
    )


def run(folder, out, tag):
    verify(folder, out, tag)
    print(
        pd.read_csv(out / "summary.csv")
        .pivot(index="trace", columns="method", values="total")
        .round(2)
        .to_string()
    )
    if tag == "parallel":
        fit(out)
    elif tag == "height":
        validate(out, folder / "forecast.csv")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    tag = (opt.folder / "plan.txt").read_text().split()[0]
    assert tag in ["parallel", "height", "normals"]
    run(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name, tag)
