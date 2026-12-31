"""Sealed-result audit for the third chapter. CPU only. Default mode reads and checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import itertools
import tempfile
from collections import Counter

import numpy as np
import pandas as pd
from verify_run import BASE, C, S, T, ROOT, check, collect, sha, validate

sys.path.insert(0, str(R("src/clipping")))
sys.path.insert(0, str(R("analysis/baselines")))
import cag_policy as policy

DATA = BASE / "validation"
G = ["model", "trace"]
A = ["cards", "method"]
K = G + A
Z = ["zoom", "L"]
M = list(policy.METRICS)
VISIBLE = ("list", "listH", "sorted", "sortedH")
tables = {}


def store(name, x):
    check(name not in tables, name)
    tables[name] = x.to_csv(
        index=False, float_format="%.13g", lineterminator="\n"
    ).encode()


def inventory():
    rows = []
    for src, total, n, r in (
        ("E1", 2880, 4, 8),
        ("E2", 9792, 24, 24),
        ("E3", 2048, 8, 8),
        ("E5", 41472, 24, 24),
    ):
        o = pd.read_csv(T / (("E2_E5" if src in ("E2", "E5") else src) + "_order.csv"))
        check(
            len(o) == n * r
            and o.groupby(A + ["slot"]).size().eq(r // n).all()
            and len(o.groupby(A + ["slot"])) == n * n,
            src,
        )
        pairs = Counter()
        for _, rnd in o.groupby("round"):
            arms = list(map(tuple, rnd.sort_values("slot")[A].values))
            check(len(set(arms)) == n, src)
            pairs.update(itertools.pairwise(arms))
        check(len(pairs) == n * (n - 1) and set(pairs.values()) == {r // n}, src)
        rnd = collect(src)
        check(
            len(rnd) == total
            and not rnd.duplicated(K + ["round"]).any()
            and rnd.groupby(K).size().eq(r).all(),
            src,
        )
        check(rnd.frames.eq(180).all() and rnd.starts.eq(180 // rnd.L).all(), src)
        listing = collect(src, "work.csv.gz")
        check(
            len(listing) == 180 * (total // r)
            and listing.largest_pool.max() <= 67108864,
            src,
        )
        ev = collect(src, "events.csv.gz")
        check(ev.groupby(K + ["round"]).n.sum().eq(180).all(), src)
        meta = pd.read_csv(T / "blocks.csv", keep_default_na=False).query(
            "source==@src"
        )
        e4 = "E4_" + src
        resources = collect(e4, "sequences.csv.gz") if src != "E1" else None
        isolated = (
            0
            if resources is None
            else resources.loc[resources.kind == "isolated", "job"].nunique()
        )
        history = (
            0
            if resources is None
            else resources.loc[resources.kind == "history", "job"].nunique()
        )
        rows.append(
            {
                "experiment": src,
                "blocks": len(meta),
                "conditions": total // r // n,
                "configs": n,
                "rounds": r,
                "paired_replays": total,
                "frames": int(rnd.frames.sum()),
                "continuous": total,
                "starts_per_input": int(rnd.drop_duplicates(G).starts.sum()),
                "slots_max": int(listing.largest_pool.max()),
                "isolated": isolated,
                "history": history,
            }
        )
        if src in ("E3", "E5"):
            units = ev.groupby(K + ["event"]).agg(
                repeats=("round", "nunique"),
                frames=("n", "sum"),
                ms=("total", "sum"),
                worst=("peak", "max"),
                over_1=("over_1", "sum"),
                over_2=("over_2", "sum"),
                over_5=("over_5", "sum"),
            )
            for k in ("mean", "p50", "p95", "p99", "peak"):
                units["median_" + k] = ev.groupby(K + ["event"])[k].median()
            store(src + "_events", units.reset_index())
    store("inventory", pd.DataFrame(rows))
    pre = pd.read_csv(R("data/GeoMol17/留出窗口预检.csv"), encoding="utf-8-sig")
    windows = []
    for name in ("G0", "G1", "G2"):
        h = pre[pre["窗口"] == name]
        check(len(h) == 7, name)
        if name != "G0":
            o = pd.read_csv(C / "windows" / name / "layers.csv")
            check(h["有效四边形"].sum() == o.quads.sum(), name)
            for k, m in (
                ("原图层", "layer"),
                ("源ZIP_SHA256", "source_sha256"),
                ("有效格点", "points"),
                ("有效四边形", "quads"),
                ("零起始列", "col"),
                ("零起始行", "row"),
            ):
                check(h[k].to_list() == o[m].to_list(), (name, k))
            check(o.min_m.min() > -20000 and o.max_m.max() < 20000, name)
        quads = h["有效四边形"].sum()
        windows.append(
            {
                "window": name,
                "col": h["零起始列"].iloc[0],
                "row": h["零起始行"].iloc[0],
                "quads": quads,
                "triangles": 2 * quads,
                "model_bytes": 20 * quads,
            }
        )
    for x, y in itertools.combinations(windows, 2):
        check(abs(x["col"] - y["col"]) >= 2800, "window intersection")
    store("windows", pd.DataFrame(windows))
    check(
        sha(T / "E3_REGIS.trace.csv")
        == sha((R("results/baselines/major/unseen/height.trace.csv"))),
        "E3 historical input",
    )
    for cam, az1, az2, el in (("P", 114.25, 277.75, 41.5), ("Q", 23.25, 196.75, 68.5)):
        same = None
        for model in ("G1", "G2", "REGIS"):
            f = pd.read_csv(
                T / f"E5_{model}.trace.csv", header=None, keep_default_na=False
            )
            f = f[f[0].str.startswith("new" + cam)]
            check(
                len(f) == 12 * 180
                and f[7].eq(el).all()
                and f.groupby([0, 6]).size().eq(90).all()
                and set(f[6]) == {az1, az2},
                (model, cam),
            )
            if same is not None:
                check(f[[0, 2, 3, 4, 5, 6, 7, 8, 9]].equals(same), cam)
            same = f[[0, 2, 3, 4, 5, 6, 7, 8, 9]]


def make_e1():
    d = pd.read_csv(T / "E1_targets.csv", keep_default_na=False).set_index("trace")
    h = pd.read_csv(T / "E1_thresholds.csv")
    order = ["az", "alpha", "target_fraction_center"]
    check(
        len(h) == 16200 and h.off_target.sum() == 0 and (h.same == 0).all(),
        "controlled input",
    )
    t = h.join(d, on="trace")
    check(
        t.groupby(order + ["frame"])[["d_bits", "F", "retained"]]
        .nunique()
        .eq(1)
        .all()
        .all(),
        "identical pre-mask samples",
    )
    check(t.hidden.eq(((t.frame // 5) % 2) * t["mask"].ne("none")).all(), "mask phases")
    coverage = pd.read_csv(T / "E1_coverage.csv")
    for _, g in coverage.groupby(["az", "alpha"]):
        check(
            g.loc[g.coverage.idxmax(), "rank"] == "high"
            and g.loc[g.coverage.idxmin(), "rank"] == "low",
            "coverage",
        )
    d = d.join(
        h.groupby("trace").agg(
            dot=("dot", "first"),
            layer=("layer", "first"),
            coverage=("coverage", "first"),
            max_pp=("delta_pp", lambda x: x.abs().max()),
            off_target=("off_target", "sum"),
        )
    )
    w = collect("E1", "work.csv.gz")
    r = collect("E1")
    check(r.updates.eq(179).all(), "E1 updates")
    y = w.query("event!='start'")
    q = y[y.method == "sorted"].set_index(["trace", "frame"])
    v = q.join(d, on="trace").reset_index()
    check(
        v.groupby(order + ["frame"]).pruned_length.nunique().eq(1).all(),
        "same bound length",
    )
    cnt = (
        q.groupby(level=0)[
            [
                "F",
                "inside",
                "eligible",
                "active",
                "pruned",
                "pruned_length",
                "hidden",
                "hidden_length",
                "found",
                "found_length",
                "visits",
            ]
        ]
        .sum()
        .astype("int64")
    )
    m = d.join(cnt.rename(columns={"visits": "Q", "pruned_length": "S"}))
    m["QH"] = m.Q - m.S
    m["S_pct"] = 100 * m.S / m.F
    m["Q_pct"] = 100 * m.S / m.Q
    m["hidden_pct"] = 100 * m.hidden_length / m.QH
    m["pruned_pct"] = 100 * m.pruned / m.active
    m["cover_pct"] = 100 * m.inside / m.F
    m["eligible_pct"] = 100 * m.eligible / m.F
    piv = lambda k: r.pivot(index=["trace", "round"], columns="method", values=k)
    a = piv("total")
    b = piv("first")
    u = piv("other_sum")
    outcome = a.copy()
    for f in ["list", "sorted"]:
        ts = a[f] - a[f + "H"]
        for col in (f, f + "H"):
            m[col] = a[col].groupby(level=0).median()
        x = ts.groupby(level=0)
        m[f + "_diff"] = x.median()
        m[f + "_q25"] = x.quantile(0.25)
        m[f + "_q75"] = x.quantile(0.75)
        m[f + "_pct"] = 100 * (ts / a[f]).groupby(level=0).median()
        m[f + "_start"] = (b[f] - b[f + "H"]).groupby(level=0).median()
        m[f + "_edit"] = (u[f] - u[f + "H"]).groupby(level=0).median()
        m[f + "_wins"] = (ts > 0).groupby(level=0).sum()
        outcome[f + "_H_saved"] = ts
        outcome[f + "_start_saved"] = b[f] - b[f + "H"]
        outcome[f + "_edits_saved"] = u[f] - u[f + "H"]
    for k, i, j in [("sorting", "list", "sorted"), ("sorting_H", "listH", "sortedH")]:
        m[k + "_ms"] = (a[i] - a[j]).groupby(level=0).median()
        m[k + "_wins"] = (a[i] > a[j]).groupby(level=0).sum()
    m["interaction_ms"] = (
        (outcome.sorted_H_saved - outcome.list_H_saved).groupby(level=0).median()
    )
    for name in VISIBLE:
        m[name + "_stage_query"] = y[y.method == name].groupby("trace")["query"].sum()
        m[name + "_stage_build"] = (
            w[(w.method == name) & (w.event == "start")].groupby("trace").build.sum()
        )
    store("E1_controls", m.reset_index())
    store("E1_paired", outcome.reset_index())
    # Same geometry and clip. Each mask condition is a separate timing block.
    k = m.reset_index().set_index(order + ["mask"])
    no = k.xs("none", level="mask")
    for_mask = []
    for mask in ("high", "low"):
        g = k.xs(mask, level="mask")
        diff = g.QH - no.QH
        check(
            diff.gt(0).all() and (g.S == no.S).all() and no.hidden_length.eq(0).all(),
            "mask contrasts",
        )
        o = pd.DataFrame(
            {
                "mask": mask,
                "extra_QH": diff,
                "new_hidden_length": g.hidden_length,
                "upper_hidden_pct": 100 * g.hidden_length / diff,
                "H_saving_change_pp": g.sorted_pct - no.sorted_pct,
                "sortedH_change_ms": g.sortedH - no.sortedH,
                "difference_Q_pct": g.Q_pct - no.Q_pct,
            }
        )
        for_mask.append(o.reset_index())
    store("E1_masks", pd.concat(for_mask, ignore_index=True))
    summary = m.groupby(["target_fraction_center", "mask"]).agg(
        cases=("S", "size"),
        S_pct=("S_pct", "median"),
        Q_pct=("Q_pct", "median"),
        list_pct=("list_pct", "median"),
        sorted_pct=("sorted_pct", "median"),
        min_sorted_pct=("sorted_pct", "min"),
        max_sorted_pct=("sorted_pct", "max"),
        QH=("QH", "median"),
    )
    store("E1_layers", summary.reset_index())


def aggregate(data, keys):
    rows = []
    for group, part in data.groupby(keys):
        value = policy.summarize(part).to_dict()
        rows.append(dict(zip(keys, group, strict=True)) | value)
    return pd.DataFrame(rows)


def e4_and_options(src):
    r = collect(src)
    w = collect(src, "work.csv.gz")
    mem = collect("E4_" + src, "sequences.csv.gz")
    card = collect("E4_" + src, "cards.csv.gz")
    mem = mem[mem.kind == "isolated"].copy()
    check(len(mem) == mem.job.nunique() and mem["returncode"].eq(0).all(), src)
    check(
        mem.groupby(K).size().eq(3).all() and not mem.duplicated(K + ["repeat"]).any(),
        src,
    )
    card = card[card.kind == "isolated"].merge(
        mem[["job", "trace"]], on="job", validate="many_to_one"
    )
    check(
        card.groupby("job").size().eq(mem.set_index("job").cards).all(), src + " cards"
    )
    check(
        card.groupby("job")
        .observed_peak.max()
        .eq(mem.set_index("job").process_gpu)
        .all(),
        src + " peak",
    )
    # Verify a matching largest pool in each independent resource run.
    by = card.groupby(K + ["repeat"]).slots.max().rename("slots").reset_index()
    mw = w[w.method.isin(VISIBLE)]
    idx = mw.groupby(K).largest_pool.idxmax()
    first = mw.loc[idx, K + ["frame", "largest_pool"]]
    hits = by.merge(first, on=K, validate="many_to_one")
    check(
        len(hits) == len(first) * 3 and hits.slots.eq(hits.largest_pool).all(),
        src + " full pool",
    )
    store(src + "_max_pool", first.sort_values(K).reset_index(drop=True))
    t = mem.groupby(K).agg(
        process_gpu=("process_gpu", "max"),
        allocated=("peak_gpu", "max"),
        simultaneous=("peak_sum", "max"),
        sum_of_highs=("sum_highs", "max"),
        pinned=("pinned", "max"),
        context_ms=("context_ms", "median"),
        setup_ms=("setup_ms", "median"),
        first_ms=("first_ms", "median"),
        first_alloc_ms=("first_alloc_ms", "median"),
        expansions=("expansions", "max"),
        last30_ms=("steady_ms", "median"),
        cold_ms=("total", "median"),
    )
    t["gpu_GB"] = t.process_gpu / 1e9
    stats = pd.DataFrame(
        card.groupby(K).agg(
            model_bytes=("model_bytes", "max"),
            peak_capacity=("capacity", "max"),
            device_context=("context", "max"),
        )
    )
    t = t.join(stats)
    store(src + "_resources", t.reset_index())
    a = r.groupby([*K, *Z])
    u = a[M + ["p50", "start_max", "B", "U", "start_sum", "other_sum", "wire"]].median()
    u = u.join(a[["peak", "start_max"]].max().add_prefix("worst_"))
    u = u.join(t[["gpu_GB", "process_gpu"]], on=K)
    check(len(t) == len(u) and not u.gpu_GB.isna().any(), src + " E4")
    out = u.reset_index()
    store(src + "_configs", out)
    return r, w, out


def h_effect(src, r, w, u):
    work = w[w.method == "sorted"].groupby([*G, "cards"])
    data = work[["F", "visits", "pruned_length", "hidden_length"]].sum()
    data["S_Q"] = 100 * data.pruned_length / data.visits
    for kind in ("list", "sorted"):
        pp = r[r.method.isin([kind, kind + "H"])].pivot(
            index=[*G, "cards", "round"],
            columns="method",
            values=["total", "start_sum", "other_sum"],
        )
        v = pp.total
        delta = v[kind] - v[kind + "H"]
        level = [0, 1, 2]
        data[kind + "_ms"] = delta.groupby(level=level).median()
        data[kind + "_pct"] = 100 * (delta / v[kind]).groupby(level=level).median()
        data[kind + "_wins"] = (delta > 0).groupby(level=level).sum()
        data[kind + "_start_ms"] = (
            (pp.start_sum[kind] - pp.start_sum[kind + "H"]).groupby(level=level).mean()
        )
        data[kind + "_edits_ms"] = (
            (pp.other_sum[kind] - pp.other_sum[kind + "H"]).groupby(level=level).mean()
        )
        data[kind + "_gap_ms"] = delta.groupby(level=level).mean()
    z = data.reset_index().merge(
        u[[*G, *Z]].drop_duplicates(), on=G, validate="many_to_one"
    )
    store(src + "_bound", z)


def e3():
    r, w, u = e4_and_options("E3")
    h_effect("E3", r, w, u)
    detail("E3", w, u)
    fpath = R("results/baselines/major/unseen/forecast.csv")
    check(
        sha(fpath)
        == "3ba1f6cc07c1cd3538501eea826ce2043166aac599cefc1552ca8822a04985e3",
        "original predictions",
    )
    f = pd.read_csv(fpath).set_index("trace")
    old = pd.read_csv(BASE / "diagnostics/six_scores.csv")
    check(
        f.choice.eq(old.loc[old.metric == "total"].set_index("trace").choice).all(),
        "original choices",
    )
    raw = r.pivot(index=["trace", "round"], columns="method", values="total")
    y = raw.groupby(level=0).median()
    old6 = y[list(policy.SIX)]
    out = f[["zoom", "L", "choice"]].copy()
    out["best6"] = old6.idxmin(axis=1)
    out["best8"] = y.idxmin(axis=1)
    out["time6"] = old6.min(axis=1)
    out["time8"] = y.min(axis=1)
    out["selected_ms"] = [y.loc[k, v] for k, v in out.choice.items()]
    out["six_loss"] = 100 * (out.selected_ms / out.time6 - 1)
    out["eight_loss"] = 100 * (out.selected_ms / out.time8 - 1)
    out["gap_pct"] = 100 * (out.time6 / out.time8 - 1)
    deltas = []
    for tr, row in out.iterrows():
        a = raw.loc[tr]
        gap = a[row.best6] - a[row.best8]
        deltas.append(
            (int((gap > 0).sum()), gap.median(), gap.quantile(0.25), gap.quantile(0.75))
        )
    out[["extra_wins", "paired_ms", "q25", "q75"]] = deltas
    store("E3_extension", out.reset_index())


def budgets(r, w, u, scores):
    strict = scores[
        (scores.strategy == "all")
        & (scores.scope == "all")
        & (scores.rule == "strict")
        & (scores.metric == "total")
    ].copy()
    key = ["budget", "limit_ms", "limit_GB"]
    store("E5_budget_cases", strict)
    summary = aggregate(strict, key)
    summary["abstain"] = summary.conditions - summary.selected
    summary["possible"] = summary.conditions - summary.no_feasible
    check(
        (summary.valid + summary.overrun == summary.selected).all()
        and (
            summary.valid + summary.false_reject + summary.overrun + summary.no_feasible
            == summary.conditions
        ).all(),
        "joint coverage",
    )
    store("E5_budget", summary)
    store("E5_budget_by_region", aggregate(strict, ["model", *key]))
    z = strict[
        (strict.budget == "peak")
        & (strict.limit_ms == 2)
        & (strict.limit_GB == 0)
        & strict.overrun
    ]
    trace = z.merge(
        u[K + ["peak", "worst_peak", "worst_start_max"]], on=K, validate="one_to_one"
    )
    counts = []
    for row in trace.itertuples():
        block = r[(r.model == row.model) & (r.trace == row.trace)].block.unique()
        check(len(block) == 1, row.trace)
        frame = pd.read_csv(C / "E5" / block[0] / (block[0] + ".frames.csv.gz"))
        f = frame[(frame.method == row.method) & (frame.cards == row.cards)].copy()
        bad = f[f.ms > 2]
        check(len(f) == 4320 and np.isclose(bad.ms.max(), row.worst_peak), row.trace)
        longest = max(
            (
                len(list(g))
                for _, rnd in f.groupby("round")
                for flag, g in itertools.groupby(rnd.ms.gt(2))
                if flag
            ),
            default=0,
        )
        counts.append(
            [len(bad), bad["round"].nunique(), bad.event.eq("start").sum(), longest]
        )
    trace[["over_frames", "over_rounds", "over_starts", "longest_run"]] = counts
    store("E5_exceed_2ms", trace)
    # A hindsight check of the intersection of feasible configurations.
    out = []
    for (budget, limit, gb), g in strict.groupby(key):
        for (z, l), cell in g.groupby(Z):
            sub = u[(u.zoom == z) & (u.L == l)]
            valid = sub.gpu_GB.le(gb) if gb else pd.Series(True, index=sub.index)
            if limit:
                valid &= sub["worst_" + budget].le(limit)
            cnt = valid.groupby([sub.cards, sub.method]).sum()
            check(len(cell) == 6 and len(cnt) == 24, "budget cell")
            out.append(
                {
                    "budget": budget,
                    "limit_ms": limit,
                    "limit_GB": gb,
                    "zoom": z,
                    "L": l,
                    "conditions": 6,
                    "feasible_conditions": int((~cell.no_feasible).sum()),
                    "valid": int(cell.valid.sum()),
                    "overrun": int(cell.overrun.sum()),
                    "abstain": int((~cell.selected).sum()),
                    "common_arms": int((cnt == 6).sum()),
                    "max_valid": int(cnt.max()),
                }
            )
    store("E5_intersections", pd.DataFrame(out))


def same_size_pairs(d):
    """Hindsight cost of sharing one configuration within a pair. No refit."""
    rows = []
    for (zoom, length), sub in d.groupby(Z):
        matrix = sub.pivot(index=["model", "camera"], columns=A, values="loss_pct")
        check(
            matrix.shape == (6, 24) and matrix.notna().all().all(),
            "matched comparisons",
        )
        for (m1, c1), (m2, c2) in itertools.combinations(matrix.index, 2):
            if m1 != m2 and c1 != c2:
                continue
            relation = (
                "cameras"
                if m1 == m2
                else ("windows" if {m1, m2} == {"G1", "G2"} else "regions")
            )
            fir = matrix.loc[m1, c1]
            sec = matrix.loc[m2, c2]
            combined = (fir + sec) / 2
            minimizer = combined.idxmin()
            rows.append(
                {
                    "zoom": zoom,
                    "L": length,
                    "contrast": relation,
                    "first_model": m1,
                    "first_camera": c1,
                    "second_model": m2,
                    "second_camera": c2,
                    "joint_cards": minimizer[0],
                    "joint_method": minimizer[1],
                    "min_joint_loss": combined.min(),
                    "same_best": fir.idxmin() == sec.idxmin(),
                    "first_on_second": sec.loc[fir.idxmin()],
                    "second_on_first": fir.loc[sec.idxmin()],
                }
            )
    pair = pd.DataFrame(rows)
    check(
        pair.groupby("contrast").size().to_dict()
        == {"cameras": 36, "windows": 24, "regions": 48},
        "pair sample",
    )
    store("E5_matched", pair)


def detail(src, w, u):
    # Stage events are diagnostic observations, not additive wall-clock components.
    k = K + ["event"]
    phases = w.groupby(k).agg(
        n=("frame", "size"),
        logical_visits=("visits", "sum"),
        candidates=("F", "sum"),
        skippable=("pruned_length", "sum"),
        hidden_length=("hidden_length", "sum"),
        found=("found", "sum"),
        overflow=("overflow", "sum"),
        recovered=("recovered", "sum"),
        max_slots=("largest_pool", "max"),
        build_ms=("build", "sum"),
        sort_ms=("sort", "sum"),
        minimum_ms=("minimum", "sum"),
        query_ms=("query", "sum"),
        recovery_ms=("recovery", "sum"),
    )
    check(phases.groupby(level=K).n.sum().eq(180).all(), src + " diagnostic frames")
    if src == "E3":
        merged = phases.groupby(level=K).sum().drop(columns="max_slots").reset_index()
        store(
            "E3_phases",
            u[K + ["B", "U", "total", "gpu_GB"]].merge(
                merged, on=K, validate="one_to_one"
            ),
        )
    else:
        store("E5_phases", phases.reset_index())
        pars = pd.read_csv(S / "predictions.csv")
        m = u.merge(
            pars[Z + A + ["B", "U", "predicted", "peak", "gpu_GB"]],
            on=Z + A,
            how="left",
            validate="many_to_one",
            suffixes=("", "_E2"),
        )
        check(len(m) == 1728 and m["predicted"].notna().all(), "predicted values")
        m["signed_pct"] = 100 * (m.predicted / m.total - 1)
        m["absolute_pct"] = m.signed_pct.abs()
        m["signed_ms"] = m.predicted - m.total
        m["start_error_ms"] = (180 / m.L) * m.B_E2 - m.start_sum
        m["other_error_ms"] = (180 - 180 / m.L) * m.U_E2 - m.other_sum
        # The median is taken separately for each component.
        m["median_residual_ms"] = m.start_sum + m.other_sum - m.total
        check(
            np.allclose(
                m.start_error_ms + m.other_error_ms + m.median_residual_ms, m.signed_ms
            ),
            "residual",
        )
        store(
            "E5_calibration",
            m[
                G
                + Z
                + A
                + [
                    "total",
                    "predicted",
                    "signed_pct",
                    "absolute_pct",
                    "signed_ms",
                    "start_error_ms",
                    "other_error_ms",
                    "median_residual_ms",
                    "worst_peak",
                    "peak_E2",
                    "gpu_GB",
                    "gpu_GB_E2",
                ]
            ],
        )


def group_bounds(frame, model="model", camera="camera"):
    """Different objectives have different minimizers. All outcomes are in-sample."""
    cells = []
    totals = []
    for label, extras in (
        ("zoom_L", []),
        ("camera", [camera]),
        ("model", [model]),
        ("both", [model, camera]),
    ):
        inputs = Z + extras
        rows = []
        for key, x in frame.groupby(inputs):
            quality = x.groupby(A).agg(
                mean_pct=("loss_pct", "mean"),
                sum_ms=("total", "sum"),
                hits=("is_best", "sum"),
            )
            optimum = quality.mean_pct.idxmin()
            bestrow = quality.loc[optimum]
            n = len(x) // 24
            check(
                len(x) == 24 * n
                and len(quality) == 24
                and x.groupby(A).size().eq(n).all(),
                label,
            )
            rows.append(
                dict(
                    group=label,
                    **dict(zip(inputs, key, strict=True)),
                    n=n,
                    best_cards=optimum[0],
                    best_method=optimum[1],
                    floor_pct=bestrow.mean_pct,
                    max_hits=int(quality.hits.max()),
                    hits_at_floor=int(bestrow.hits),
                    minimum_sum=quality.sum_ms.min(),
                )
            )
        a = pd.DataFrame(rows)
        o = frame.groupby(G).total.min().sum()
        totals.append(
            {
                "group": label,
                "groups": len(rows),
                "n": a.n.sum(),
                "mean_floor_pct": np.average(a.floor_pct, weights=a.n),
                "max_hits": a.max_hits.sum(),
                "hits_at_floor": a.hits_at_floor.sum(),
                "suite_floor_pct": 100 * (a.minimum_sum.sum() / o - 1),
            }
        )
        cells.extend(rows)
    return pd.DataFrame(cells), pd.DataFrame(totals)


def score_limits(r, actual, ref):
    d = actual.copy()
    d["camera"] = d.trace.str[3]
    d["O"] = d.groupby(G).total.transform("min")
    d["is_best"] = d.total.eq(d.O)
    check(d.is_best.sum() == 72, "unique minimizers")
    d["loss_pct"] = 100 * (d.total / d.O - 1)
    same_size_pairs(d)
    cells, stats = group_bounds(d)
    store("E5_information", stats)
    store("E5_groups", cells)
    # Loss compared with the best arm when one part of the choice is fixed.
    d = d.merge(
        ref[G + ["cards", "method"]].rename(columns={"cards": "nc", "method": "mc"}),
        on=G,
        validate="many_to_one",
    )
    info = ref.copy().set_index(G)
    info["best_if_cards_fixed"] = d[d.cards == d.nc].groupby(G).total.min()
    info["best_if_method_fixed"] = d[d.method == d.mc].groupby(G).total.min()
    info["cards_agree"] = info.cards == info.oracle_cards
    info["method_agree"] = info.method == info.oracle_method
    info["card_cost_pct"] = 100 * (info.best_if_cards_fixed / info.O - 1)
    info["within_card_pct"] = 100 * (info.S - info.best_if_cards_fixed) / info.O
    info["method_cost_pct"] = 100 * (info.best_if_method_fixed / info.O - 1)
    info["within_method_pct"] = 100 * (info.S - info.best_if_method_fixed) / info.O
    for i, j in [
        ("card_cost_pct", "within_card_pct"),
        ("method_cost_pct", "within_method_pct"),
    ]:
        check(
            np.allclose(info[i] + info[j], info.loss_pct)
            and info[[i, j]].min().min() > -1e-8,
            "diagnostic decomposition",
        )
    store("E5_error", info.reset_index())
    # Remove the same round for every arm in a block. Keep all choices fixed.
    grid = r.pivot(index=K, columns="round", values="total").sort_index()
    v = grid.to_numpy()
    meta = d.set_index(K).reindex(grid.index)
    selected = (meta.nc.to_numpy() == grid.index.get_level_values("cards")) & (
        meta.mc.to_numpy() == grid.index.get_level_values("method")
    )
    check(
        np.array_equal(selected.reshape(72, 24).sum(axis=1), np.ones(72)),
        "one choice per condition",
    )
    loo = []
    arr = []
    for idx, col in enumerate(grid):
        subset = np.median(np.delete(v, idx, axis=1), axis=1)
        group = subset.reshape(72, 24)
        loss = 100 * (subset[selected] / group.min(axis=1) - 1)
        refwin = meta.is_best.to_numpy()
        best = group.min(axis=1)
        same = subset[refwin] == best
        sample = meta.reset_index()[G + Z + A + ["camera"]].copy()
        sample["total"] = subset
        sample["is_best"] = sample.total.eq(sample.groupby(G).total.transform("min"))
        sample["loss_pct"] = 100 * (
            sample.total / sample.groupby(G).total.transform("min") - 1
        )
        bounds = {}
        for label, extras in (
            ("zoom_L", []),
            ("camera", ["camera"]),
            ("model", ["model"]),
        ):
            k = Z + extras
            avg = sample.groupby(k + A).loss_pct.mean()
            bounds[label] = avg.groupby(level=k).min().mean()
        loo.append(
            dict(
                omitted=col,
                first=(loss == 0).sum(),
                near5=(loss <= 5).sum(),
                mean_pct=loss.mean(),
                stable=same.sum(),
                **bounds,
            )
        )
        arr.append(
            pd.DataFrame(
                {"loss": loss, "stable": same}, index=grid.index.droplevel(A).unique()
            ).reset_index()
        )
    store("E5_loo", pd.DataFrame(loo))
    condition = (
        pd.concat(arr)
        .groupby(G)
        .agg(
            min_pct=("loss", "min"),
            max_pct=("loss", "max"),
            always_best=("loss", lambda v: (v == 0).all()),
            always_near5=("loss", lambda v: (v <= 5).all()),
            stable=("stable", "all"),
        )
    )
    store("E5_stability", condition.reset_index())


def contract(r, score):
    nominal = score[
        score.limit_ms.eq(0)
        & score.limit_GB.eq(0)
        & score.scope.eq("all")
        & score.rule.eq("strict")
        & score.metric.eq("total")
    ]
    grouped = nominal.set_index(G + ["strategy"])
    time = r.set_index(K + ["round"]).total.unstack("round")
    comparisons = []
    for case, sc in nominal.groupby(G):
        pick = grouped.loc[(*case, "all")]
        selected = time.loc[(*case, pick.cards, pick.method)]
        for strategy in (*[k for k in policy.STRATEGIES if k != "all"], "best"):
            base = grouped.loc[(*case, strategy)] if strategy != "best" else None
            cards, method = (
                (base.cards, base.method)
                if base is not None
                else (pick.oracle_cards, pick.oracle_method)
            )
            comp = time.loc[(*case, cards, method)]
            delta = comp - selected
            comparisons.append(
                {
                    "model": case[0],
                    "trace": case[1],
                    "strategy": strategy,
                    "cards": pick.cards,
                    "method": pick.method,
                    "other_cards": cards,
                    "other_method": method,
                    "median_ms": delta.median(),
                    "q25": delta.quantile(0.25),
                    "q75": delta.quantile(0.75),
                    "min_ms": delta.min(),
                    "max_ms": delta.max(),
                    "wins": (delta > 0).sum(),
                    "ties": (delta == 0).sum(),
                    "losses": (delta < 0).sum(),
                    "delta_medians": comp.median() - selected.median(),
                    "paired_pct": 100 * (delta / comp).median(),
                }
            )
    store("E5_pairs", pd.DataFrame(comparisons))


def e5():
    r, w, u = e4_and_options("E5")
    h_effect("E5", r, w, u)
    detail("E5", w, u)
    for name in ("training", "residual15", "same_path", "predictions", "forecast"):
        tables["locked_" + name] = (S / (name + ".csv")).read_bytes()
    forecasts = pd.read_csv(S / "forecast.csv")
    f = (
        forecasts[forecasts.rule == "strict"]
        .drop(columns="rule")
        .reset_index(drop=True)
    )
    g = (
        forecasts[forecasts.rule == "practical"]
        .drop(columns="rule")
        .reset_index(drop=True)
    )
    check(f.equals(g) and len(f) == 2016, "strict vs practical")
    forecasts2 = forecasts[
        (forecasts.budget == "none")
        & (forecasts.limit_GB == 0)
        & (forecasts.rule == "strict")
    ]
    grid = forecasts2.pivot(index=Z, columns="strategy", values=["cards", "method"])
    protocols = []
    for (z, l), d in grid.iterrows():
        protocols.append(
            dict(
                zoom=z,
                L=l,
                **{
                    strategy: str(d["cards"][strategy]) + "/" + d["method"][strategy]
                    for strategy in policy.STRATEGIES
                },
            )
        )
    store("E5_forecast", pd.DataFrame(protocols))
    out = []
    for (model, trace, z, l), df in u.groupby(policy.GROUP):
        policy_in = df.sort_values(A)
        x = policy.score_condition(
            policy_in, forecasts[(forecasts.zoom == z) & (forecasts.L == l)]
        )
        out.append(
            x.assign(model=model, trace=trace, frames=180, zoom=z, L=l, camera=trace[3])
        )
    s = pd.concat(out, ignore_index=True)
    check(len(s) == 46080, "strategy scores")
    primary = s[s.limit_ms.eq(0) & s.limit_GB.eq(0)]
    check(
        primary.valid.all() and primary.feasible.isin([24, 8]).all(),
        "unrestricted evaluations",
    )
    all_strict = primary[
        (primary.scope == "all")
        & (primary.strategy == "all")
        & (primary.rule == "strict")
    ]
    ref = all_strict[all_strict.metric == "total"]
    check(len(ref) == 72 and len(ref[Z].drop_duplicates()) == 12, "forecast conditions")
    store("E5_primary", all_strict)
    store("E5_scores", aggregate(primary, ["strategy", "scope", "metric", "rule"]))
    store("E5_regions", aggregate(all_strict, ["metric", "model"]))
    store("E5_cameras", aggregate(all_strict, ["metric", "model", "camera"]))
    store(
        "E5_decisions",
        aggregate(ref, Z).merge(pd.DataFrame(protocols), on=Z, validate="one_to_one"),
    )
    store(
        "E5_coverage",
        aggregate(
            s[s.metric == "total"],
            ["strategy", "scope", "rule", "budget", "limit_ms", "limit_GB"],
        ),
    )
    budgets(r, w, u, s)
    contract(r, s)
    score_limits(r, u, ref)


def memory_residuals():
    """Post hoc decomposition of E5 memory differences. Never used to score choices."""
    cost = pd.read_csv(S / "training.csv")[["zoom", *A, "gpu_GB"]].rename(
        columns={"gpu_GB": "dev_GB"}
    )
    development = collect("E4_E2", "cards.csv.gz")
    model = development.loc[
        development.model.eq("REGIS") & development.kind.eq("isolated"), "model_bytes"
    ].unique()
    check(len(model) == 1 and model[0] == 1675387360, "calibration geometry")
    mem = collect("E4_E5", "cards.csv.gz")
    sizes = mem.groupby("model").model_bytes.agg(["min", "max"])
    check(
        sizes["min"].eq(sizes["max"]).all()
        and sizes["min"].to_dict()
        == {"G1": 1199921540, "G2": 1261573120, "REGIS": 1675387360},
        "E5 geometry",
    )
    r = collect("E5").groupby(K + Z).total.median().reset_index()
    h = collect("E4_E5", "sequences.csv.gz").groupby(K).process_gpu.max()
    d = r.join(h, on=K).merge(cost, on=["zoom", *A], validate="many_to_one")
    d["model_bytes"] = d.model.map(sizes["min"])
    d["adjusted_bytes"] = (
        (d.dev_GB * 1e9).round().astype("int64") - int(model[0]) + d.model_bytes
    )
    d["residual_MB"] = (d.adjusted_bytes - d.process_gpu) / 1e6
    check(len(d) == 1728 and d.notna().all().all(), "memory diagnostics")
    store("E5_memory_shift", d)
    rows = []
    for cap in (2, 2.5, 3):
        for (m, tr), group in d.groupby(G):
            allowed = group.process_gpu.le(cap * 1e9)
            screen = group.adjusted_bytes.le(cap * 1e9)
            shared = allowed & screen
            best = group.loc[allowed, "total"].min()
            kept = group.loc[shared, "total"].min()
            rows.append(
                {
                    "limit_GB": cap,
                    "model": m,
                    "trace": tr,
                    "feasible": allowed.sum(),
                    "retained": screen.sum(),
                    "retained_feasible": shared.sum(),
                    "missed": (allowed & ~screen).sum(),
                    "missed_lists": (
                        allowed & ~screen & group.method.isin(VISIBLE)
                    ).sum(),
                    "infeasible_retained": (screen & ~allowed).sum(),
                    "original_retained": group.dev_GB.le(cap).sum(),
                    "best_ms": best,
                    "best_retained_feasible_ms": kept,
                    "gap_pct": 100 * (kept / best - 1),
                }
            )
    store("E5_memory_screen", pd.DataFrame(rows))


def diagnostic_controls():
    import cag_checks

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cag_checks.reduce(C / "checks", base)
        for tag in ("coverage", "feedback", "reset", "occlusion"):
            tables["checks_" + tag] = (base / (tag + ".csv")).read_bytes()


def main(write=False):
    validate()
    inventory()
    make_e1()
    e3()
    e5()
    memory_residuals()
    diagnostic_controls()
    if write:
        DATA.mkdir(exist_ok=True)
    for k, data in tables.items():
        dest = DATA / (k + ".csv")
        if write and (not dest.exists() or dest.read_bytes() != data):
            dest.write_bytes(data)
        check(dest.is_file() and dest.read_bytes() == data, dest)
    print("Verified", len(tables), "analysis tables from the completed experiment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Update compact tables only in results/tables/validation.",
    )
    args = parser.parse_args()
    main(args.write)
