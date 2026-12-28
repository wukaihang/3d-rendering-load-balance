"""Verify one complete block, then reduce within-round frame times. CPU only."""

import numpy as np
import pandas as pd
from cag_policy import require

BASE = ["batch", "host", "model", "block", "trace"]
RUN = [*BASE, "round", "trace_order", "slot", "cards", "method"]
DEVICE = [*RUN, "frame", "gpu"]
EVENTS = ("start", "same", "fixed_retreat", "fixed_other", "mask_retreat", "mask_other")
N = 1920 * 1080


def load_block(stem, design, source, model, traces, pilot=False):
    def read(k):
        x = pd.read_csv(str(stem) + "." + k + ".csv.gz")
        require(
            set(x.trace) == set(traces)
            and set(x.model) == {model}
            and x.block.eq(stem.name).all()
            and set(x.batch) == {"pilot" if pilot else source}
            and x.host.nunique() == 1,
            k + " identifiers",
        )
        return x

    inputs, frames, wall, audit, stage = map(read, ("input", "frames", "wall", "audit", "stage"))
    require(
        {
            inputs.host.iloc[0],
            frames.host.iloc[0],
            wall.host.iloc[0],
            audit.host.iloc[0],
            stage.host.iloc[0],
        }
        == {inputs.host.iloc[0]},
        "different hosts",
    )
    require(
        len(inputs) == 180 * len(traces)
        and inputs.frame.eq(inputs.groupby("trace").cumcount()).all()
        and inputs.notna().all().all()
        and inputs.event.isin(EVENTS).all(),
        "input inventory",
    )
    order = pd.read_csv(design / (("E2_E5" if source in ("E2", "E5") else source) + "_order.csv"))
    if pilot:
        order = order[order["round"] == 1]
    arms = order[["round", "slot", "cards", "method"]]
    contract = []
    for r, a in arms.groupby("round"):
        for j, name in enumerate(traces if r % 2 else traces[::-1], 1):
            contract.append(a.assign(trace=name, trace_order=j))
    expected = pd.concat(contract, ignore_index=True)
    require(wall[expected.columns].equals(expected), "wrong treatment or start order")
    require(not wall.duplicated(RUN).any() and len(frames) == len(wall) * 180, "run coverage")
    require(frames.frame.eq(np.tile(np.arange(180), len(wall))).all(), "frame coverage")
    require(
        frames[RUN].equals(wall[RUN].loc[wall.index.repeat(180)].reset_index(drop=True)),
        "frame assignments",
    )
    for x in (wall, frames, audit):
        require(x[["global_key", "color"]].eq(0).all().all(), "missing or wrong image")
    require(
        frames.notna().all().all()
        and wall.notna().all().all()
        and frames.ms.ge(0).all()
        and wall.wall_ms.gt(0).all()
        and frames[["fallback", "grow"]].eq(0).all().all(),
        "timing or growth",
    )
    at = expected[expected["round"] == 1]
    expected_device = at.loc[at.index.repeat(at.cards * 180)].reset_index(drop=True)
    const = ["trace", "trace_order", "slot", "cards", "method"]
    for name, x, r in (("audit", audit, 0), ("stage", stage, -1)):
        require(x[const].equals(expected_device[const]) and x["round"].eq(r).all(), name + " order")
        pos = x.groupby(["trace", "cards", "method"]).cumcount()
        require(
            x.gpu.eq(pos % x.cards).all() and x.frame.eq(pos // x.cards).all(), name + " device coverage"
        )
    require(stage.notna().all().all() and stage.loc[:, "seed":].ge(0).all().all(), "stage data")
    index = ["trace", "frame"]
    timeline = inputs.set_index(index).event
    require(
        frames.event.eq(timeline.reindex(pd.MultiIndex.from_frame(frames[index])).values).all(),
        "event mismatch",
    )
    require(frames.phase.eq("same").equals(frames.event.eq("same")), "static frame")
    require(
        frames[frames.cards.eq(1)][["payload", "index_bytes", "control"]].eq(0).all().all(),
        "single-device wire",
    )
    require(frames.control.eq(8 * (frames.cards - 1) * frames.event.ne("same")).all(), "control bytes")
    frames["wire"] = frames.payload + frames.index_bytes + frames.control
    wires = frames[frames.method != "V"].groupby(["trace", "cards", "frame"])[
        ["payload", "index_bytes", "control"]
    ]
    require(wires.nunique().eq(1).all().all(), "unequal delta protocol")
    audit = audit.join(timeline, on=index)
    processed = audit.event.ne("same")
    for col, applicable in [
        ("local", processed),
        ("remote", processed & audit.gpu.ne(0) & audit.method.ne("V")),
    ]:
        require(
            audit[col].notna().equals(applicable) and audit.loc[applicable, col].eq(0).all(),
            "missing " + col,
        )
    first = audit[audit.frame == 0]
    require(first.live.eq(first.changed).all(), "warm-up leak")
    gpu_keys = ["trace", "cards", "frame", "gpu"]
    common = audit.groupby(gpu_keys)[["live", "changed"]].nunique()
    require(common.eq(1).all().all(), "local counts differ")
    lists = audit[audit.method.isin(["list", "listH", "sorted", "sortedH"]) & processed]
    require(
        lists.loc[:, "F":"max_depth"].notna().all().all() and lists.active.le(N).all(), "missing intervals"
    )
    require(
        lists.active.eq(lists.pruned + lists.hidden + lists.found).all()
        and lists.found.eq(lists.live).all()
        and lists.F.eq(lists.pruned_length + lists.hidden_length + lists.found_length).all(),
        "three classes",
    )
    counts = lists.groupby(gpu_keys)
    require(
        counts.size().eq(4).all()
        and counts[
            [
                "F",
                "active",
                "pruned",
                "hidden",
                "found",
                "pruned_length",
                "hidden_length",
                "found_length",
                "inside",
                "eligible",
                "max_depth",
            ]
        ]
        .nunique()
        .eq(1)
        .all()
        .all(),
        "unequal list inputs",
    )
    q = lists.pivot(index=gpu_keys, columns="method", values="visits")
    reference = lists[lists.method == "list"].set_index(gpu_keys)
    require(
        (q["list"] - q.listH).eq(reference.pruned_length).all()
        and (q.sorted - q.sortedH).eq(reference.pruned_length).all()
        and q["list"].eq(reference.F).all(),
        "unexplained candidate visits",
    )
    if source == "E1":
        quantiles = pd.read_csv(design / "E1_thresholds.csv")
        h = quantiles[quantiles.trace.isin(traces)].set_index(index)
        observed = reference.groupby(level=index)[["F", "inside"]].sum()
        require(
            observed.F.eq(h.F).all()
            and observed.inside.eq(h.retained).all()
            and inputs.set_index(index).d.eq(h.d_bits).all(),
            "threshold mismatch",
        )
    else:
        prefix = audit[audit.method.eq("top4HC") & processed]
        require(
            prefix.overflow.ge(prefix.missing).all()
            and prefix.missing.ge(prefix.recovered).all()
            and prefix.prefix_hit.add(prefix.recovered).eq(prefix.live).all(),
            "prefix audit",
        )
        paths = audit[audit.method.isin(["final", "finalC"]) & audit.event.eq("start")]
        require(
            paths.groupby(gpu_keys)[["clusters", "fragments", "changed", "live"]]
            .nunique()
            .eq(1)
            .all()
            .all(),
            "different start paths",
        )
    return inputs, frames, wall, audit, stage


def summarize_block(stem, design, source, model, traces, pilot=False):
    inputs, f, w, a, s = load_block(stem, design, source, model, traces, pilot)
    group = f.groupby(RUN, sort=False)
    views = f.event == "start"
    updates = ~views & f.event.ne("same")
    r = group.agg(
        total=("ms", "sum"),
        peak=("ms", "max"),
        frames=("ms", "size"),
        wire=("wire", "sum"),
        builds=("build", "sum"),
        first=("ms", "first"),
    )
    r["B"] = f[views].groupby(RUN).ms.mean()
    r["start_max"] = f[views].groupby(RUN).ms.max()
    r["U"] = f[updates].groupby(RUN).ms.mean()
    r["starts"] = f[views].groupby(RUN).size()
    r["start_sum"] = f[views].groupby(RUN).ms.sum()
    r["other_sum"] = r.total - r.start_sum
    r["updates"] = f[updates].groupby(RUN).size().reindex(r.index, fill_value=0)
    r["wall"] = w.set_index(RUN).wall_ms
    for p in (50, 95, 99):
        r[f"p{p}"] = group.ms.quantile(p / 100, interpolation="linear")
    require(
        r.U.isna().equals(r.updates.eq(0)) and r.drop(columns=["U"]).notna().all().all(),
        "aggregate missing",
    )
    event_keys = RUN + ["event"]
    g = f.groupby(event_keys, sort=False)
    e = g.agg(
        n=("ms", "size"),
        total=("ms", "sum"),
        mean=("ms", "mean"),
        peak=("ms", "max"),
        minimum=("ms", "min"),
        first=("ms", "first"),
        last=("ms", "last"),
    )
    for p in (50, 95, 99):
        e[f"p{p}"] = g.ms.quantile(p / 100, interpolation="linear")
    for limit in (1, 2, 5):
        e[f"over_{limit}"] = f.ms.gt(limit).groupby([f[k] for k in event_keys], sort=False).sum()
    require(
        np.allclose(e.total.groupby(level=RUN).sum().reindex(r.index), r.total, atol=1e-7, rtol=0), "events"
    )
    if source == "E1":
        data = pd.read_csv(design / "E1_targets.csv").assign(L=180, model="REGIS")
    else:
        data = pd.read_csv(design / "conditions.csv")
        data = data[(data.experiment == source) & (data.model == model)]
    data = data.set_index(["model", "trace"])[["zoom", "L"]]
    r = r.reset_index().join(data, on=["model", "trace"])
    require((r.starts * r.L == 180).all(), "wrong dwell")
    # Logical visits, including negative queries, are measured only in the
    # audit. Per-device event spans overlap. Keep both maxima and raw spans.
    k = [*BASE, "cards", "method", "frame"]
    stage = s.groupby(k, sort=False)[list(s.loc[:, "seed":].columns)].max()
    counts = a.groupby(k, sort=False)[
        [
            "live",
            "changed",
            "clusters",
            "fragments",
            "F",
            "active",
            "pruned",
            "hidden",
            "found",
            "pruned_length",
            "hidden_length",
            "found_length",
            "inside",
            "eligible",
            "visits",
            "overflow",
            "missing",
            "recovered",
            "prefix_hit",
            "dirty_tiles",
        ]
    ].sum(min_count=1)
    counts["max_depth"] = a.groupby(k, sort=False).max_depth.max()
    counts["largest_pool"] = a.groupby(k, sort=False).F.max()
    counts = counts.join(stage).join(inputs.set_index(["trace", "frame"]).event, on=["trace", "frame"])
    return r, e.reset_index(), counts.reset_index()
