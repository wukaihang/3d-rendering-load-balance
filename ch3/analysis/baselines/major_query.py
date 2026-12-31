"""Audit the sorting by height-bound factorial control, without pooling batches."""

from pathlib import Path
import argparse
import pandas as pd
from major_stats import save

INDEX = ["trace", "frame", "gpu"]


def reduce(folder, out):
    summary = pd.read_csv(out / "summary.csv").set_index(["batch", "trace", "method"])
    delta = pd.read_csv(out / "pairs.csv")
    delta = delta[delta.metric == "total"].set_index(
        ["batch", "trace", "baseline", "method"]
    )
    controls = []
    for spec in (folder / "plan.txt").read_text().splitlines():
        res = spec.split()[0]
        assert res in ("hd", "uhd")
        pixels = 1920 * 1080 * (4 if res == "uhd" else 1)

        def read(suffix):
            table = (
                pd.read_csv(folder / (res + "." + suffix + ".csv"))
                .set_index(INDEX)
                .sort_index()
            )
            assert table.index.is_unique and table.notna().all().all()
            return table

        linear = read("linear")
        sorted_h = read("bounded")
        sorted_base = read("queries")
        common = "F active exhausted max_depth eligible admitted errors".split()
        cases = (folder / (res + ".cases.txt")).read_text().splitlines()
        expected = len(cases)
        assert expected in (1, 6) and int(spec.split()[3]) in (6, 30)
        assert set(linear.index.get_level_values("trace")) == {
            row.split()[0] for row in cases
        }
        assert len(linear) == expected * 4 * 180 and linear.errors.eq(0).all()
        if expected == 1:
            assert set(linear.index.get_level_values("trace")) == {"s4d180"}
        pd.testing.assert_frame_equal(linear[common], sorted_base[common])
        pd.testing.assert_frame_equal(
            linear[common + ["pruned", "saved"]], sorted_h[common + ["pruned", "saved"]]
        )
        assert (linear.Q == linear.F - linear.saved).all()
        assert (sorted_h.Q == sorted_base.Q - sorted_h.saved).all()
        # Early termination cannot save work on intervals eliminated by the height gate.
        assert (linear.Q - sorted_h.Q == linear.F - sorted_base.Q).all() and (
            linear.Q >= sorted_h.Q
        ).all()
        assert (linear.pruned <= linear.exhausted).all() and (
            linear.saved >= linear.pruned
        ).all()
        audit = pd.read_csv(folder / (res + ".audit.gz")).set_index(INDEX + ["method"])
        assert audit.index.is_unique
        local = linear.active - linear.exhausted
        for arm in spec.split()[4:]:
            b = audit.xs(arm, level="method").sort_index()
            assert b.index.equals(linear.index)
            if arm == "V":
                # The direct in-place merge overwrites V's GPU 0 after its local
                # key check. The profiler sees the UNION at 0, local counts at 1..3.
                remote = b.index.get_level_values("gpu") > 0
                assert b.live[remote].equals(local[remote])
                union = b.live.xs(0, level="gpu")
                parts = local.groupby(level=INDEX[:2])
                assert (
                    union.ge(parts.max()).all()
                    and union.le(parts.sum().clip(upper=pixels)).all()
                )
            else:
                assert b.live.eq(local).all(), arm
            if arm in ("sorted", "sortedH", "listH"):
                assert b.csr_bytes.eq(
                    {"listH": linear, "sortedH": sorted_h, "sorted": sorted_base}[
                        arm
                    ].bytes
                ).all()
        assert (linear.bytes > 4 * pixels).all() and (sorted_h.bytes > 4 * pixels).all()
        view = pd.read_csv(
            folder / (res + ".trace.csv"), header=None, usecols=[0, 2, 5]
        )
        view.columns = ["trace", "frame", "event"]
        prof = pd.read_csv(folder / (res + ".profile.csv"))
        assert (
            prof.notna().all().all() and not prof.duplicated(INDEX + ["method"]).any()
        )
        assert set(prof.method) == {"list", "listH", "sorted", "sortedH"}
        for _, group in prof.groupby("method"):
            assert group.set_index(INDEX).sort_index().index.equals(linear.index)
        prof = prof.merge(view, on=INDEX[:2], validate="m:1")
        assert (
            prof.loc[prof.event.eq("edit"), ["fill_ms", "sort_ms", "build_ms"]]
            .eq(0)
            .all()
            .all()
        )
        assert prof.loc[prof.event.eq("new_view"), "build_ms"].gt(0).all()
        assert prof.query_ms.gt(0).all()
        per_card = linear.assign(sort=sorted_base.Q, both=sorted_h.Q).groupby(INDEX[:2])
        frame = per_card.sum()
        frame["max_depth"] = per_card.max_depth.max()
        frame = frame.join(view.set_index(["trace", "frame"]), validate="1:1")
        assert frame.event.isin(["new_view", "edit"]).all()
        save(frame.reset_index(), out / (res + "_counts.csv"))
        for t, x in frame.groupby(level="trace"):
            v = x.loc[x.event.eq("edit")]
            updates = len(v)
            if not updates:
                v = x
            m = summary.loc[(res, t), :]
            row = {
                "batch": res,
                "trace": t,
                "updates": updates,
                "F": v.F.mean(),
                "Q": v["sort"].mean(),
                "QH": v.both.mean(),
                "linearH_Q": v.Q.mean(),
                "bound_saved": v.saved.mean(),
                "order_saved": (v.F - v["sort"]).mean(),
            }
            for method in m.index:
                row[method] = m.at[method, "total"]
                row[method + "_U"] = m.at[method, "U"]
                row[method + "_B"] = m.at[method, "B"]
            for l, r in [
                ("list", "listH"),
                ("sorted", "sortedH"),
                ("listH", "sortedH"),
                ("final", "sortedH"),
            ]:
                p = delta.loc[(res, t, l, r)]
                row[l + "_minus_" + r] = p.median_ms
                row[r + "_wins_vs_" + l] = p.wins
            controls.append(row)
    data = pd.DataFrame(controls)
    save(data, out / "factorial.csv")
    print(
        data["batch trace F Q linearH_Q QH V final list listH sorted sortedH".split()]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    reduce(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name)
