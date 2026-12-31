"""Independent checks for per-pixel height tests and compact work lists."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
from major_stats import save


def reduce(folder, out):
    d = pd.read_csv(folder / "prefix.csv.gz")
    a = pd.read_csv(folder / "parallel.audit.gz")
    keys = ["trace", "frame", "gpu"]
    assert (
        d.errors.eq(0).all()
        and (d.recovered <= d.missing).all()
        and d.missing.le(d.overflow).all()
    )
    assert set(d.method) == {"top4", "top4C", "top4H", "top4HC"}
    assert (
        d.groupby(keys).size().eq(4).all() and not d.duplicated(keys + ["method"]).any()
    )
    assert (
        (
            d.groupby(keys)[
                ["F", "active", "retained", "overflow", "hit", "recovered"]
            ].nunique()
            == 1
        )
        .all()
        .all()
    )
    assert (
        d.bytes == 108086400 + 4 * 2073600 * d.method.str.contains("H").astype(int)
    ).all()
    mask = d.pivot(index=keys, columns="method", values="missing")
    assert (
        mask.top4.eq(mask.top4C).all()
        and mask.top4H.eq(mask.top4HC).all()
        and mask.top4.ge(mask.top4H).all()
    )
    for arm, compact in [("final", "finalC"), ("top4", "top4C"), ("top4H", "top4HC")]:
        cols = [
            "clusters",
            "fragments",
            "dirty",
            "changed",
            "live",
            "directory",
            "groups",
        ]
        left = a[a.method.eq(arm)].set_index(keys)[cols].sort_index()
        right = a[a.method.eq(compact)].set_index(keys)[cols].sort_index()
        assert len(left) == len(mask)
        pd.testing.assert_frame_equal(left, right)
    d = d.merge(
        a[keys + ["method", "dirty", "clusters", "fragments", "live"]],
        on=keys + ["method"],
        validate="1:1",
    )
    assert (d.hit + d.recovered == d.live).all()
    b = (
        d.groupby(["trace", "method"])[
            [
                "F",
                "active",
                "overflow",
                "missing",
                "recovered",
                "hit",
                "live",
                "retained",
                "dirty",
                "clusters",
                "fragments",
            ]
        ]
        .sum()
        .reset_index()
    )
    b["miss_active"] = b.missing / b.active
    b["recovery_yield"] = b.recovered / b.missing.replace(0, float("nan"))
    save(b, out / "coverage.csv")
    print(
        pd.read_csv(out / "summary.csv")
        .pivot(index="trace", columns="method", values="total")
        .round(2)
        .to_string()
    )
    print(
        b[b.trace.str.endswith("180") & b.method.isin(["top4", "top4H"])][
            [
                "trace",
                "method",
                "missing",
                "recovered",
                "dirty",
                "clusters",
                "fragments",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, nargs="?", default=Path(R("results/baselines/major/bounds"))
    )
    ap.add_argument("--out", type=Path)
    opt = ap.parse_args()
    reduce(opt.folder, opt.out or opt.folder.parent / "derived" / opt.folder.name)
