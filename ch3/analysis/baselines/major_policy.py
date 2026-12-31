"""Recompute the non-clairvoyant selector, offline replay plan, and paired regret."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
from major_stats import differences, save
from major_states import METHODS


def reduce(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    prices = pd.read_csv(folder / "training.csv").set_index(["zoom", "method"])
    per_arm = []
    choices = []
    checks = []
    for line in (folder / "plan.txt").read_text().splitlines():
        tag, model, cards, rounds, *arms = line.split()
        assert (
            int(cards) == 4
            and int(rounds) == 7
            and arms == METHODS + ["lag", "known", "replay"]
        )
        spec = pd.read_csv(
            folder / (tag + ".cases.txt"), sep=r"\s+", names=["trace", "zoom", "length"]
        ).set_index("trace")
        d = pd.read_csv(folder / (tag + ".csv.gz"))
        a = pd.read_csv(folder / (tag + ".audit.gz"))
        idx = ["trace", "method", "round"]
        assert d.wrong.eq(0).all() and (d.ms > 0).all()
        assert set(d.trace) == set(spec.index) and set(d.method) == set(arms)
        assert set(d["round"]) == set(range(-3, 8))
        assert (
            d.frame.eq(d.groupby(idx).cumcount()).all()
            and d.frame.lt(d.trace.map(spec.length)).all()
        )
        assert len(d) == spec.length.sum() * (3 * 4 + 8 * 7)
        assert set(d.loc[d["round"] < 0, "method"]) == set(METHODS)
        assert not a.duplicated(["trace", "method", "frame", "gpu"]).any()
        assert a.gpu.between(0, 3).all() and a.csr_bytes.nunique() == 1
        check_keys = ["trace", "method", "frame", "selected"]
        v = d[d["round"] == 0].set_index(check_keys)
        assert (
            len(a) == 4 * len(v)
            and a.groupby(check_keys).size().reindex(v.index).eq(4).all()
        )
        assert d.groupby(idx + ["view"]).cumcount().add(1).eq(d.age).all()
        assert d.groupby(["trace", "method", "view"]).selected.nunique().eq(1).all()
        assert (
            d.groupby(["trace", "frame", "selected"])[
                ["payload", "index", "control", "phase"]
            ]
            .nunique()
            .eq(1)
            .all()
            .all()
        )
        assert (
            d[d.method.isin(METHODS)]
            .method.eq(d[d.method.isin(METHODS)].selected)
            .all()
        )
        d["wire"] = d.payload + d["index"] + d.control
        for trace, z in d.groupby("trace"):
            spans = z.groupby("view").age.max()
            assert sorted(spans.tolist()) == sorted([1, 3, 6, 10, 20, 50] * 4)
            assert len(spans) == 24 and list(spans.index) == list(range(24))
            cal = (
                z[z["round"] < 0]
                .groupby(["view", "method", "round"])
                .ms.sum()
                .groupby(["view", "method"])
                .median()
                .unstack()
            )
            selected = z.groupby(["view", "method"]).selected.first().unstack()
            b = prices.loc[spec.loc[trace, "zoom"]].loc[METHODS]

            def choice(length):
                return (b.B + (length - 1) * b.U).idxmin()

            for view, length in spans.items():
                previous = 1 if view == 0 else spans[view - 1]
                before = choice(previous)
                known = choice(length)
                oracle = cal.loc[view, METHODS].idxmin()
                assert (
                    selected.loc[view, "lag"] == before
                    and selected.loc[view, "known"] == known
                )
                # Ties below the six-decimal CSV precision are treated as tied.
                replay = selected.loc[view, "replay"]
                assert (
                    cal.loc[view, replay] - cal.loc[view, oracle] <= 0.000002 * length
                )
                choices.append(
                    dict(
                        batch=tag,
                        trace=trace,
                        view=view,
                        length=length,
                        previous=previous,
                        lag=before,
                        known=known,
                        replay=replay,
                        **cal.loc[view, METHODS].to_dict(),
                    )
                )
        t = (
            d[d["round"] > 0]
            .groupby(idx)
            .agg(
                total=("ms", "sum"),
                wire=("wire", "sum"),
                p95=("ms", lambda s: s.quantile(0.95)),
            )
        )
        w = pd.read_csv(
            folder / (tag + ".wall"), names=["trace", "round", "method", "wall"]
        ).set_index(idx)
        assert t.index.equals(w.index.sort_values())
        per_arm.append(t.join(w, validate="1:1").reset_index().assign(batch=tag))
        checks.append(
            dict(
                batch=tag,
                frames=len(d),
                audit_gpu_frames=len(a),
                wrong=d.wrong.sum(),
                mask_errors=0,
            )
        )
    total = pd.concat(per_arm, ignore_index=True)
    s = (
        total.drop(columns="round")
        .groupby(["batch", "trace", "method"])
        .median()
        .reset_index()
    )
    p, ds = differences(total)
    save(s, out / "summary.csv")
    save(total, out / "rounds.csv")
    save(p, out / "pairs.csv")
    save(ds, out / "differences.csv")
    save(pd.DataFrame(checks), out / "checks.csv")
    ch = pd.DataFrame(choices)
    save(ch, out / "choices.csv")
    rows = []
    for (batch, name), g in total.groupby(["batch", "trace"]):
        c = ch[(ch.batch == batch) & (ch.trace == name)]
        for col in ["total", "wall"]:
            vals = g.pivot(index="round", columns="method", values=col)
            row = dict(batch=batch, trace=name, metric=col, **vals.median().to_dict())
            best = vals[METHODS].median().idxmin()
            row["best"] = best
            row["best_ms"] = row[best]
            for arm in ["lag", "known", "replay"]:
                regret = 100 * (vals[arm] / vals.replay - 1)
                row[arm + "_excess"] = regret.median()
                row[arm + "_p25"] = regret.quantile(0.25)
                row[arm + "_p75"] = regret.quantile(0.75)
                row[arm + "_vs_fixed"] = (100 * (vals[arm] / vals[best] - 1)).median()
                row[arm + "_switches"] = (c[arm] != c[arm].shift()).sum() - 1
                row[arm + "_matches"] = (c[arm] == c.replay).sum()
            rows.append(row)
    result = pd.DataFrame(rows)
    save(result, out / "regret.csv")
    print(folder, sum(r["frames"] for r in checks), "verified output rows")
    print(
        result[result.metric == "total"][
            [
                "batch",
                "trace",
                "best",
                "best_ms",
                "lag",
                "known",
                "replay",
                "lag_excess",
                "known_excess",
                "lag_vs_fixed",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, nargs="?", default=Path(R("results/baselines/major/policy"))
    )
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    reduce(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name)
