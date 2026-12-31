"""Cross-region checks. Only the four previously fitted methods enter forecasts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
from major_stats import save
from major_states import audit, validate, METHODS


def evaluate(folder, out):
    audit(folder, "geo", out)
    summaries = pd.read_csv(out / "summary.csv")
    f = summaries[summaries.batch.eq("geo") & summaries.method.isin(METHODS)]
    save(f, out / "transport.csv")
    validate(out / "transport.csv", folder / "forecast.csv", out)
    a = pd.read_csv(folder / "geo.audit.gz")
    z = pd.read_csv(folder / "prefix.csv.gz")
    assert set(z.method) == {"top4HC"} and z.errors.eq(0).all()
    assert len(z) == 14 * 180 * 4 and (z.recovered <= z.missing).all()
    keys = ["trace", "frame", "gpu"]
    d = a[a.method.eq("top4HC")].merge(z, on=keys, validate="1:1")
    assert d.live.eq(d.hit + d.recovered).all()
    p = a[a.method.isin(["final", "finalC"])]
    assert (
        p.groupby(keys)[["clusters", "fragments", "dirty", "live", "changed"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    q = pd.read_csv(folder / "geo.queries.csv")
    assert q.set_index(keys).F.sort_index().equals(z.set_index(keys).F.sort_index())
    r = z.groupby("trace")[
        ["F", "active", "missing", "recovered", "hit", "overflow"]
    ].sum()
    r["miss_active"] = r.missing / r.active
    save(r.reset_index(), out / "coverage.csv")
    v = pd.read_csv(out / "validation.csv")
    print(
        "GeoMol17", v.hit.sum(), len(v), "matched, maximum excess", v.excess_pct.max()
    )
    print(
        summaries.pivot(index="trace", columns="method", values="total")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, nargs="?", default=Path(R("results/baselines/major/geo"))
    )
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    evaluate(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name)
