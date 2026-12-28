"""C01–C05. Check coverage before attributing zero errors. No GPU is needed."""

import argparse
from pathlib import Path

import pandas as pd
from major_equivalence import ARMS, WINNERS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def four(x, remote, processed=None):
    if processed is None:
        processed = pd.Series(True, index=x.index)
    for key, mask in (("local", processed), ("remote", processed & remote)):
        require(
            x[key].notna().equals(mask) and x.loc[mask, key].eq(0).all(), f"{key} error or missing audit"
        )
    require(x[["global_key", "color"]].eq(0).all().all(), "global or color error")


def feedback(x, tag):
    require(not x.duplicated(["trace", "injected", "wall", "frame"]).any(), "feedback duplicates")
    require(x.notna().all().all() and set(x.wall) == {0, 1}, "incomplete feedback")
    real = {"slow": 181, "rapid": 181}
    if tag == "fresh":
        real.update(medium=181, mixed=246)
    expected = {(tr, 0): n for tr, n in real.items()}
    if tag == "fresh":
        expected["mixed", 1] = 246
    require(set(zip(x.trace, x.injected)) == set(expected), "feedback cases")
    summaries = []
    for (tr, inj), n in expected.items():
        prev = None
        for path in (0, 1):
            a = x[(x.trace == tr) & (x.injected == inj) & (x.wall == path)].reset_index(drop=True)
            require(a.frame.tolist() == list(range(n)) and a.reset.iloc[0] == 1, "feedback ordering")
            require(a["use"].eq(a.build + a.reuse).all() and a.gate.between(4, 120).all(), "gate")
            same = a.phase.eq("same")
            require(same.any() and a.loc[same, "T"].eq(a.loc[same, "prior_T"]).all(), "static T")
            require(a.loc[~same, "T"].gt(0).all() and a.build.sum() > 0, "missing feedback")
            for k in ["B", "T"]:
                require(
                    a["prior_" + k].eq(a[k].shift().where(a.reset.eq(0), 0)).all(), "feedback continuity"
                )
            if inj:
                cols = ["age", "gate", "use", "build", "reuse", "phase", "prior_B", "prior_T", "B", "T"]
                require(
                    {4, 120} <= set(a.gate) and ((a.prior_B > 0) & (a.prior_T < 0.05)).any(),
                    "missing limits",
                )
                if prev is not None:
                    pd.testing.assert_frame_equal(prev, a[cols], check_exact=True)
                prev = a[cols]
            summaries.append(
                [
                    tag,
                    tr,
                    inj,
                    path,
                    n,
                    same.sum(),
                    a.build.sum(),
                    a.reuse.sum(),
                    " ".join(map(str, a.frame[a.build.eq(1)])),
                    a.gate.min(),
                    a.gate.max(),
                ]
            )
    return summaries


def reduce(src, out):
    require((src / "end.utc").exists(), "missing completion record")
    out.mkdir(exist_ok=True, parents=True)

    def read(name):
        return pd.read_csv(src / (name + ".csv"))

    ctl = feedback(read("fresh.feedback"), "fresh") + feedback(read("cross.feedback"), "cross")
    pd.DataFrame(
        ctl,
        columns=[
            "model",
            "trace",
            "injected",
            "wall",
            "frames",
            "static",
            "builds",
            "reuse",
            "build_frames",
            "gate_min",
            "gate_max",
        ],
    ).to_csv(out / "feedback.csv", index=False)
    a = read("domain")
    require(len(a) == 29 and a.test.is_unique and a.rejected.eq(a.expected_rejection).all(), "domain tests")
    a = read("intervals")
    require(
        a.interval.tolist() == list(range(256))
        and a.queries.eq(27).all()
        and a.filter(regex="_errors$").eq(0).all().all(),
        "CPU interval oracle",
    )
    q = read("threshold")
    require(
        q.order.tolist() == [0, 1]
        and q.nonempty.eq(a.length.gt(0).sum()).all()
        and q.thresholds.eq(3 * q.nonempty).all()
        and q.errors.eq(0).all(),
        "threshold edges",
    )
    e = pd.read_csv(src / "equivalence.csv", dtype={"actual_key": str, "expected_key": str})
    require(
        set(e.method) == set(ARMS)
        and e.pixels.eq(1920 * 1080).all()
        and e.expected_key.eq(e.actual_key).all()
        and e.errors.eq(0).all(),
        "synthetic oracle",
    )
    four(e, ~e.method.isin(["V", "incV", "direct"]), e.frame.ne(10))
    for _, g in e.groupby("method"):
        keys = list(map(int, g.actual_key))
        require(
            g.frame.tolist() == list(range(13))
            and g.phase.eq("same").equals(g.frame.eq(10))
            and keys[8] != keys[9] == keys[10],
            "same ID or static frame",
        )
        for k, v in zip(keys, WINNERS, strict=True):
            require(k == 2**64 - 1 if v == -1 else (k & 0xFFFFFFFF) == 2 * 128 * v, "tie")
    b = read("fallback")
    require(
        set(b.method) == {"final", "finalC", "listH", "sortedH", "top4HC"}
        and all(g.frame.tolist() == list(range(8)) for _, g in b.groupby("method"))
        and b.fallback.eq(1).equals(b.frame.isin([2, 3]))
        and b.moved.eq(1).equals(b.frame.ne(3)),
        "fallback sequences",
    )
    four(b, b.cards.gt(1) & b.fallback.eq(0))
    c = read("endpoint")
    u = read("endpoint.edges")
    cols = ["az", "el", "nz", "gpu", "nonempty"]
    require(
        len(c) == len(u) == 32
        and not u.duplicated(cols[:-1]).any()
        and u.checks.eq(3 * u.nonempty).all()
        and u.errors.eq(0).all(),
        "real threshold counts",
    )
    pd.testing.assert_frame_equal(c[cols], u[cols])
    h = read("endpoint.witness")
    require(
        h.step.tolist() == [-1, 0, 1]
        and h.reference.eq(h.sortedH).all()
        and h.loc[1, "m_bits"] == h.loc[1, "d_bits"]
        and h.loc[1, "endpoint_only"] != h.loc[1, "reference"],
        "endpoint shortcut not detected",
    )
    records = []
    for layout, n in [("one", 1), ("row", 4), ("layer", 4)]:
        f = read(layout + ".pixels")
        v = read(layout + ".audit")
        keys = ["trace", "method", "frame"]
        require(
            len(f) == 36 * 2 * 3 * 2
            and len(v) == len(f) * n
            and not f.duplicated(keys).any()
            and not v.duplicated(keys + ["gpu"]).any()
            and set(f.method) == {"V", "incV", "final"}
            and set(v.gpu) == set(range(n))
            and f.wrong.eq(0).all()
            and v.groupby(keys).size().eq(n).all(),
            "reset coverage",
        )
        require(
            set(f.trace) == {f"z4e{el}_{r}" for el in [42, 88] for r in range(36)}
            and set(f.frame) == {0, 1}
            and set(map(tuple, f[keys].values)) == set(map(tuple, v[keys].values)),
            "reset input",
        )
        four(f, f.method.eq("final") & (n > 1))
        initial = v[v.frame == 0]
        require(initial.live.eq(initial.changed).all(), "warmup leaked")
        records.append(
            [layout, n, len(f), len(v), len(initial), int((initial.live != initial.changed).sum())]
        )
    pd.DataFrame(records, columns=["layout", "cards", "checks", "gpu_frames", "initial", "invalid"]).to_csv(
        out / "reset.csv", index=False
    )
    frames = []
    for name, k, steps in [("regis", 3, 180), ("dgm", 2, 180), ("row", 9, 60), ("layer", 9, 60)]:
        v = read(name + ".visibility")
        require(
            v.trace.nunique() == k
            and all(x.frame.tolist() == list(range(steps)) for _, x in v.groupby("trace")),
            "missing visibility trace",
        )
        four(
            v.rename(
                columns={
                    "local_errors": "local",
                    "remote_errors": "remote",
                    "global_key_errors": "global_key",
                    "color_errors": "color",
                }
            ),
            pd.Series(True, index=v.index),
        )
        require(
            v[["control_key_errors", "control_color_errors"]].eq(0).all().all()
            and v[v.reset == 1][["suppressed", "stale", "wrong_keys", "wrong_colors"]].eq(0).all().all(),
            "fault control",
        )
        if name == "regis":
            witness = v[(v.trace == "rapid") & v.frame.between(5, 9)]
            require(
                witness.suppressed.iloc[0] > 0
                and witness.wrong_keys.iloc[:2].eq(0).all()
                and witness.wrong_keys.iloc[2:].gt(0).any(),
                "no delayed exposure",
            )
        frames.append(v.assign(dataset=name))
    df = pd.concat(frames, ignore_index=True)
    summary = (
        df[df.reset.eq(0)]
        .groupby(["dataset", "trace"])
        .agg(
            updates=("frame", "size"),
            changes=("local_remote_changes", "sum"),
            suppressed=("suppressed", "sum"),
            stale=("stale", "sum"),
            peak_stale=("stale", "max"),
            error_frames=("wrong_keys", lambda v: (v > 0).sum()),
            key_errors=("wrong_keys", "sum"),
            color_errors=("wrong_colors", "sum"),
        )
    )
    require(((summary.suppressed > 0) & (summary.key_errors == 0)).any(), "no occluded negative control")
    summary.to_csv(out / "occlusion.csv")
    counts = {
        "intervals": len(a),
        "queries": int(a.queries.sum() * 3),
        "equivalence": len(e),
        "fallback": len(b),
        "endpoint_intervals": int(c.nonempty.sum()),
        "overestimates": int(c.wrong_endpoint.sum()),
        "threshold_checks": int(u.checks.sum()),
        "normal_visibility": len(df),
    }
    pd.DataFrame([counts]).to_csv(out / "coverage.csv", index=False)
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    reduce(args.source, args.destination)
