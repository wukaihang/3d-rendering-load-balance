"""Absolute comparisons and independent best fixed layout by camera, not paired across processes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import pandas as pd
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "folder", type=Path, nargs="?", default=Path(R("results/baselines/major/derived/m8"))
)
args = parser.parse_args()
out = args.folder
d = pd.read_csv(out / "summary.csv")
assert set(d.batch) == {"row", "layer"} and set(d.method) == {"V", "incV", "final"}
assert len(d) == 54
rows = []
for trace, t in d.groupby("trace"):
    x = t.pivot(index="batch", columns="method", values="total")
    y = t.pivot(index="batch", columns="method", values="wire")
    assert (y.V == y.incV).all()
    r = {"trace": trace}
    for arm in x.columns:
        r[arm + "_min"] = x[arm].min()
        r[arm + "_layout"] = x[arm].idxmin()
        for part in ["row", "layer"]:
            r[arm + "_" + part] = x.loc[part, arm]
            r[arm + "_" + part + "_MB"] = y.loc[part, arm] / 1e6
    r["saving_vs_incV_pct"] = 100 * (1 - r["final_min"] / r["incV_min"])
    r["saving_vs_V_pct"] = 100 * (1 - r["final_min"] / r["V_min"])
    r["saving_vs_best_baseline_pct"] = 100 * (
        1 - r["final_min"] / min(r["V_min"], r["incV_min"])
    )
    rows.append(r)
pd.DataFrame(rows).to_csv(out / "best_layout.csv", index=False, float_format="%.9g")
