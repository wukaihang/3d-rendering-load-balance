"""CPU-only reduction of archival records, no CUDA and no model required."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
import numpy as np


def frames(path, methods, length):
    data = pd.read_csv(path)
    assert not data[["wrong", "mask_errors"]].to_numpy().any()
    assert set(data.method) == set(methods)
    index = ["trace", "round", "method"]
    group = data.groupby(index)
    assert data.frame.eq(group.cumcount()).all()
    assert group.size().eq(length).all()
    assert len(group) == data.trace.nunique() * 7 * len(methods)
    assert set(data["round"]) == set(range(-1, 6))
    return data[data["round"] > 0].copy()


def save(df, name):
    df.to_csv(out / name, index=False, float_format="%.9g")


def reduce_primary():
    results = []
    for batch in ["fresh", "cross"]:
        data = frames(
            Path(R("results/baselines/coord")) / (batch + ".csv.gz"),
            ["V", "DU", "costV3", "incV", "fullID", "final"],
            180,
        )
        data["wire"] = data.payload + data["index"] + data.control
        for trace, d in data.groupby("trace"):
            x = d.groupby(["round", "method"]).sum(numeric_only=True).unstack()
            t = x.ms
            r = {"batch": batch, "trace": trace, **t.median().to_dict()}
            for a, b in [
                ("V", "final"),
                ("V", "incV"),
                ("incV", "final"),
                ("fullID", "final"),
            ]:
                r[a + "_" + b + "_pct"] = (100 * (1 - t[b] / t[a])).median()
            r["bytes_saved_pct"] = (100 * (1 - x.wire.final / x.wire.V)).median()
            for method in ["incV", "final"]:
                r[method + "_p95_us"] = (
                    d[d.method == method].groupby("round").ms.quantile(0.95).median()
                    * 1000
                )
            results.append(r)
    save(pd.DataFrame(results), "main.csv")


def reduce_dwell():
    folder = Path(R("results/baselines/revision/parallel"))
    data = frames(folder / "parallel.csv.gz", ["V", "final", "list"], 360)
    wall = pd.read_csv(
        folder / "parallel.wall", names=["trace", "round", "method", "ms"]
    )
    sums = data.groupby(["trace", "round", "method"]).ms.sum()
    cont = wall.set_index(["trace", "round", "method"]).ms.sort_index()
    assert sums.index.equals(cont.index)
    rows = []
    for key, v in [("sum_frames", sums), ("continuous", cont)]:
        for t, trial in v.unstack().groupby(level="trace"):
            assert len(trial) == 5
            z, l = map(int, t[1:].split("d"))
            delta = trial.V - trial.final
            rows.append(
                dict(
                    trace=t,
                    zoom=z,
                    dwell=l,
                    metric=key,
                    **trial.median().to_dict(),
                    final_vs_V_pct=(100 * delta / trial.V).median(),
                    wins=int((delta > 0).sum()),
                    final_vs_list_wins=int((trial.final < trial["list"]).sum()),
                )
            )
    save(pd.DataFrame(rows).sort_values(["zoom", "dwell", "metric"]), "dwell.csv")


def reduce_space():
    def read(b):
        d = pd.read_csv(R("results/baselines/revision") / (b + ".audit.gz"))
        return d[d.method == "final"]

    one = read("one").set_index(["trace", "frame"]).live
    rows = []
    for batch in ["row", "layer"]:
        d = read(batch)
        assert not d.duplicated(["trace", "frame", "gpu"]).any()
        for name, x in d.groupby("trace"):
            live = x.groupby("frame").live.sum()
            assert len(x) == 240 and len(live) == 60
            ratio = live / one.loc[name].replace(0, np.nan)
            clusters = x.groupby("gpu").clusters.sum()
            rows.append(
                dict(
                    batch=batch,
                    trace=name,
                    overlap_first=ratio.loc[0],
                    overlap_mean=ratio.mean(),
                    imbalance=clusters.max() / clusters.min(),
                    remote_live=x.loc[x.gpu > 0, "live"].mean() / 2073600,
                    **{f"clusters{i}": k for i, k in clusters.items()},
                )
            )
    save(pd.DataFrame(rows), "space.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path(R("results/baselines/major/history"))
    )
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    reduce_primary()
    reduce_dwell()
    reduce_space()
