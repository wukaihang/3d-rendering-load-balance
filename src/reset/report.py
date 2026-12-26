"""Recompute paired summaries and check the recorded execution timelines."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from policy import LIMIT, METHODS, score

out = Path(sys.argv[1])
rng = np.random.default_rng(705)


def read(name):
    if name.startswith("sweep_"):
        return pd.concat(
            [read(name.replace("sweep_", key + "_")) for key in ["full", "lower"]],
            ignore_index=True,
        )
    if name.startswith("scan_"):
        return pd.concat(
            [read(name.replace("scan_", key + "_")) for key in ["hot", "edge"]],
            ignore_index=True,
        )
    p = out / (name + ".csv")
    return pd.read_csv(p if p.exists() else str(p) + ".gz")


def save(name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.12g")


def compare(pairs, meta, data, method, metrics):
    for other in data.method.unique():
        if other == method:
            continue
        a = data[data.method == method].set_index("rep")
        b = data[data.method == other].set_index("rep")
        for metric in metrics:
            x = (a[metric] - b[metric]).to_numpy()
            assert np.isfinite(x).all()
            lo, hi = np.percentile(
                np.median(rng.choice(x, (20000, len(x))), axis=1), [2.5, 97.5]
            )
            pairs.append(
                dict(
                    **meta,
                    candidate=method,
                    baseline=other,
                    metric=metric,
                    difference=np.median(x),
                    low=lo,
                    high=hi,
                    wins=(x < 0).sum(),
                    n_pairs=len(x),
                )
            )


def render(prefix=""):
    rounds = []
    for source in ["cells", "tile", "extra"]:
        df = read(prefix + source)
        assert df.wrong_pixels.eq(0).all()
        expected = {
            "single",
            "dual",
            "H1",
            "K",
            "V",
            "C1",
            "DU",
            "DC",
            "DF",
            "simple",
            "skip",
            "reference",
        }
        if prefix:
            expected = {"single", "skip", "previous", "skipDF", "costOnly", "reference"}
        assert (
            df.groupby(["trace", "zoom"])
            .method.apply(lambda x, ref=expected: set(x) == ref)
            .all()
        )
        assert (
            len(df[df.method == "reference"])
            == 600 * {"cells": 4, "tile": 1, "extra": 2}[source]
        )
        for (tr, z, m), d in df.groupby(["trace", "zoom", "method"]):
            if m == "reference":
                continue
            assert len(d) == 2400
            c = d[d["round"] == 0]
            for rep, x in d.groupby("round"):
                assert x.frame.tolist() == list(range(600))
                if rep:
                    rounds.append(
                        {
                            "model": source,
                            "trace": tr,
                            "zoom": z,
                            "method": m,
                            "rep": rep,
                            "p95": np.percentile(x.ms, 95, method="inverted_cdf"),
                            "total": x.ms.sum(),
                            "remote_B": x.remote_B.sum(),
                            "peak_B": x.peak_B.max(),
                            "clusters": c.clusters.sum(),
                            "fragments": c.fragments.sum(),
                            "raster": x.raster_ms.sum(),
                            "rebuild": x.rebuild.sum(),
                            "query_ms": x.query_ms.sum(),
                            "build_ms": x.build_ms.sum(),
                            "errors": x.wrong_pixels.sum(),
                        }
                    )
    save(prefix + "render_rounds", rounds)
    df = pd.DataFrame(rounds)
    keys = ["model", "trace", "zoom"]
    pairs = []
    for k, d in df.groupby(keys):
        compare(pairs, dict(zip(keys, k)), d, "skip", ["p95", "total", "raster"])
    save(prefix + "render_pairs", pairs)
    med = df.groupby(keys + ["method"]).median().reset_index().drop(columns="rep")
    for metric in ["p95", "total"]:
        med = med.merge(
            med[med.method == "single"][keys + [metric]], on=keys, suffixes=("", "_ref")
        )
        med[metric + "_speedup"] = med.pop(metric + "_ref") / med[metric]
    save(prefix + "render", med)


def live(prefix):
    keys = ["mix", "n", "seed", "method"]
    df = read(prefix + "_requests")
    copies = read(prefix + "_copies")
    runs = read(prefix + "_runs")
    sizes = read(prefix + "_blocks").set_index("block").bytes.to_dict()
    expected = {"sweep": 144, "matched": 72, "scan": 756}
    assert len(runs) == expected[prefix] and not runs.duplicated(keys).any()
    assert runs.groupby(["mix", "n", "method"]).seed.nunique().eq(3).all()
    assert len(df.groupby(keys)) == len(runs) == len(copies.groupby(keys))
    df["ms"] = df.end - df.due
    df["queue"] = df.start - df.dispatch
    assert (df.ms >= 0).all() and (df.queue >= 0).all() and (df.end >= df.start).all()
    assert (df.dispatch >= df.due).all()
    summaries = []
    # Hold the measured dispatch time and routing fixed. Common service times
    # are a queue sensitivity check only, with no counterfactual migration.
    aligned = []
    pairs = []
    transfers = copies.groupby(keys)
    for k, d in df.groupby(keys[:-1]):
        assert set(d.method) == set(METHODS)
        byreq = d.groupby(["tenant", "frame"])
        assert byreq.size().eq(len(METHODS)).all()
        assert byreq[["state", "block", "due"]].nunique().eq(1).all().all()
        common = (d.end - d.start).groupby([d.tenant, d.frame]).median().to_dict()
        for m, x in d.groupby("method"):
            busy = [0.0] * 4
            normalized = []
            for r in x.sort_values("dispatch").itertuples():
                start = max(r.dispatch, busy[r.gpu])
                busy[r.gpu] = start + common[r.tenant, r.frame]
                normalized.append((r.tenant, busy[r.gpu] - r.due))
            per = pd.DataFrame(normalized, columns=["tenant", "ms"])
            q = per.groupby("tenant").ms.quantile(0.95)
            miss = (per.ms > LIMIT).groupby(per.tenant).mean()
            aligned.append(
                dict(
                    zip(keys, (*k, m)),
                    p95=q.max(),
                    late=miss.max(),
                    passed=((q <= LIMIT) & (miss <= 0.05)).sum(),
                )
            )
            assert not x.duplicated(["tenant", "frame"]).any()
            assert x.tenant.nunique() == k[1]
            assert len(x) == k[1] * (
                24 if prefix != "sweep" else 2 * ((len(sizes) + k[1] - 1) // k[1])
            )
            assert (x.groupby("tenant").frame.min() == 0).all()
            assert x.groupby("tenant").size().nunique() == 1
            y = transfers.get_group((*k, m))
            y0 = y[y.kind == "preload"]
            home = {
                b: b % 4 if b % 4 in set(g.gpu) else g.gpu.min()
                for b, g in y0.groupby("block")
            }
            assert set(home) == set(range(16))
            assert y.gpu.between(0, 3).all() and y.slot.between(0, 8).all()
            assert y0.slot.lt(8).all()
            writes = y[y.kind != "preload"].sort_values("start")
            assert (writes.start >= writes.groupby("gpu").ready.shift().fillna(0)).all()
            if prefix == "matched":
                assert (x.block == 0).sum() == 24
                assert x[x.block == 0].tenant.nunique() == (1 if k[0] == "solo" else 8)
            waste = 0
            # Reconstruct the interval [ready, next write) for each slot.
            visits = {}
            for r in x.itertuples():
                visits.setdefault((r.gpu, r.slot), []).append(r)
            for loc, z in y.groupby(["gpu", "slot"]):
                assert loc[1] < 9
                reads = visits.pop(loc, [])
                old = -1
                last = -float("inf")
                writes = list(z.sort_values("start").itertuples())
                for i, w in enumerate(writes):
                    assert w.old == old and w.start >= last and w.ready >= w.start
                    assert sizes[w.block] == w.bytes
                    if w.kind != "preload":
                        assert home.get(old) != loc[0]
                    end = writes[i + 1].start if i + 1 < len(writes) else float("inf")
                    matched = [r for r in reads if w.ready <= r.dispatch < end]
                    for r in matched:
                        assert r.block == w.block and r.end <= end
                        reads.remove(r)
                    if not matched and w.kind == "replica":
                        waste += w.bytes
                    last = w.ready
                    old = w.block
                assert not reads
            assert not visits
            tenants = x.groupby("tenant").ms
            p = tenants.quantile(0.95)
            dispatch_wait = (x.dispatch - x.due).groupby(x.tenant).quantile(0.95).max()
            queue_wait = x.queue.groupby(x.tenant).quantile(0.95).max()
            service_time = (x.end - x.start).groupby(x.tenant).quantile(0.95).max()
            late = (x.ms > LIMIT).groupby(x.tenant).mean()
            passed = (p <= LIMIT) & (late <= 0.05)
            touched = sum(sizes[b] for b in x.block.unique())
            if prefix == "sweep":
                assert touched == sum(sizes.values()) > 24564 * 4 * 2**20
            summaries.append(
                dict(
                    zip(keys, (*k, m)),
                    p95=p.max(),
                    dispatch_p95=dispatch_wait,
                    queue_p95=queue_wait,
                    service_p95=service_time,
                    replica_B=y[y.kind == "replica"].bytes.sum(),
                    demand_B=y[y.kind == "demand"].bytes.sum(),
                    p99=tenants.quantile(0.99).max(),
                    late=late.max(),
                    fairness=p.max() / p.min(),
                    passed=passed.sum(),
                    allpass=int(passed.all()),
                    copy_B=y[y.kind != "preload"].bytes.sum(),
                    waste_B=waste,
                    unique_B=touched,
                )
            )
    stats = pd.DataFrame(summaries).merge(runs, on=keys, validate="one_to_one")
    save(prefix + "_rounds", stats)
    save(prefix + "_aligned", aligned)
    save(prefix + "_failures", stats[stats.allpass == 0])
    # A row shows the first device holding the protected copy, plus every
    # secondary slot, with complete upload intervals retained in copies.
    initial = copies[copies.kind == "preload"].copy()
    initial["preferred"] = initial.gpu == initial.block % 4
    initial = initial.sort_values(["preferred", "gpu"], ascending=[False, True])
    initial["home_gpu"] = initial.groupby(keys + ["block"]).gpu.transform("first")
    initial["instances"] = initial.groupby(keys + ["block"]).gpu.transform("size")
    save(
        prefix + "_initial",
        initial.drop(columns=["preferred", "old", "kind"]).sort_values(
            keys + ["gpu", "slot"]
        ),
    )
    perf = read(prefix + "_calibration")
    perf = perf[(perf.kind != "render") & (perf.repetition > 0)].copy()
    perf["GBps"] = perf.bytes / perf.ms / 1e6
    save(
        prefix + "_bandwidth",
        perf.groupby(["kind", "gpu", "destination", "bytes"])
        .GBps.median()
        .reset_index(),
    )

    for (mix, n), d in stats.groupby(["mix", "n"]):
        compare(
            pairs,
            {"mix": mix, "n": n},
            d.rename(columns={"seed": "rep"}),
            "rescue",
            ["p95", "late", "p99"],
        )
    save(prefix + "_pairs", pairs)
    med = (
        stats.groupby(["mix", "n", "method"])
        .median()
        .reset_index()
        .drop(columns="seed")
    )
    save(prefix + "_summary", med)
    cap = []
    for (mix, m), d in stats.groupby(["mix", "method"]):
        p = d.groupby("n").allpass.mean()
        cap.append(
            {
                "mix": mix,
                "method": m,
                "strict": max(p[p == 1].index, default=0),
                "majority": max(p[p > 0.5].index, default=0),
                "tested_max": max(p.index),
            }
        )
    save(prefix + "_capacity", cap)
    # Compare identical requests. These are paired outcomes, not causal effects.
    delta = []
    for k, d in df.groupby(keys[:-1]):
        a = d[d.method == "rescue"].set_index(["tenant", "frame"])
        writes = transfers.get_group((*k, "rescue"))
        writes = writes[writes.kind == "replica"]
        ready = writes.groupby("block").ready.min().to_dict()
        target = a.block.isin(ready)
        other_tenant = ~a.index.get_level_values("tenant").isin(
            a[target].index.get_level_values("tenant")
        )
        after = a.dispatch >= a.block.map(ready)
        for baseline in ["pair", "jaros", "window", "burst", "wait"]:
            b = d[d.method == baseline].set_index(["tenant", "frame"]).reindex(a.index)
            saved = (a.ms <= LIMIT) & (b.ms > LIMIT)
            lost = (b.ms <= LIMIT) & (a.ms > LIMIT)
            delta.append(
                dict(
                    zip(keys[:-1], k),
                    baseline=baseline,
                    saved=saved.sum(),
                    saved_after=(saved & after).sum(),
                    lost=lost.sum(),
                    non_target_tenant_queue_ms=(a.queue - b.queue)[other_tenant].sum(),
                    non_target_tenant_lost=(lost & other_tenant).sum(),
                    other_lost=(lost & ~target).sum(),
                    other_queue_ms=(a.queue - b.queue)[~target].sum(),
                )
            )
    save(prefix + "_effects", delta)


def matched():
    rows = []
    for readers, duration in [(1, 32), (8, 4)]:
        for prob in [0.25, 1.0]:
            for ms in (2, 6):
                terms = score(readers, duration, prob, [(0, ms)] * 2, ms, 4, 0, 0.2)
                rows.append(
                    {
                        "readers": readers,
                        "duration": duration,
                        "hits": readers * duration,
                        "probability": prob,
                        "service": ms,
                        "saved": terms[0],
                        "net": terms[-1],
                        "copy": int(terms[-1] > 0),
                    }
                )
    save("equal_hits_model", rows)


render()
render("control_")
matched()
for name in sys.argv[2:]:
    live(name)
