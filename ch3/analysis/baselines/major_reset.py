"""Independent census of first-frame audit counters and differential regression."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse
import pandas as pd
from major_inventory import sources
from major_stats import save

BASE = Path(R("results/baselines/major"))
IDX = ["trace", "method", "frame"]
ROWS = IDX + ["gpu"]


def regression(folder, out):
    assert (folder / "end.utc").exists()
    out.mkdir(parents=True, exist_ok=True)
    counts = []
    for layout, cards in [("one", 1), ("row", 4), ("layer", 4)]:
        old = None
        for version in ["before", "after"]:
            stem = version + "." + layout
            a = pd.read_csv(folder / (stem + ".audit.gz"))
            p = pd.read_csv(folder / (stem + ".pixels.csv"))
            assert not a.duplicated(ROWS).any() and not p.duplicated(IDX).any()
            assert len(a) == cards * 36 * 2 * 3 * 2 and len(p) == 36 * 2 * 3 * 2
            assert p.wrong.eq(0).all() and set(p.frame) == {0, 1}
            assert set(p.method) == {"V", "incV", "final"}
            assert (
                set(a.trace)
                == set(p.trace)
                == {v + "_" + str(i) for v in ("z4e42", "z4e88") for i in range(36)}
            )
            assert a.groupby(IDX).size().eq(cards).all()
            if old is None:
                old = (a, p)
            else:
                pd.testing.assert_frame_equal(old[1], p, check_exact=True)
                fields = [c for c in a if c not in ("changed", "raster")]
                pd.testing.assert_frame_equal(
                    old[0][fields], a[fields], check_exact=True
                )
                assert old[0].changed[a.frame.ne(0)].equals(a.changed[a.frame.ne(0)])
            initial = a[a.frame.eq(0)]
            bad = initial.changed.ne(initial.live)
            if version == "after":
                assert not bad.any()
            counts.append(
                dict(
                    version=version,
                    layout=layout,
                    cards=cards,
                    initial_rows=len(initial),
                    invalid_counts=bad.sum(),
                    max_discrepancy=(initial.live - initial.changed).abs().max(),
                    checked_outputs=len(p),
                    mismatches=p.wrong.sum(),
                )
            )
    data = pd.DataFrame(counts)
    save(data, out / "reset_regression.csv")
    print(data.to_string(index=False))


def census(out):
    summaries = []
    residual = []
    for group, tag, f, *_ in sources():
        if group == "original" or tag.startswith(("policy/", "arch/")):
            continue
        a = pd.read_csv(f.with_suffix(".audit.gz"), usecols=ROWS + ["live", "changed"])
        assert not a.duplicated(ROWS).any()
        first = a[a.frame.eq(0)]
        bad = first[first.changed.ne(first.live)]
        if len(bad):
            residual.append(bad.assign(record=tag, source=group))
            # Never use a suspect diagnostic to infer traffic or the remote delta rate.
            assert bad.method.isin(["V", "incV"]).all(), tag
        data = pd.read_csv(f.with_suffix(".csv.gz"), usecols=IDX + ["round", "payload"])
        payload = data[data["round"].eq(0)].set_index(IDX).payload
        sent = 0
        if a.gpu.max() > 0:
            remote = a[(a.gpu > 0) & a.method.ne("costV3")]
            # Cross-check every individual GPU after reset, using all locally exact arms.
            steady = remote[remote.frame.ne(0)].groupby(["trace", "frame", "gpu"])
            assert steady.changed.nunique().eq(1).all(), tag
            assert steady.live.nunique().eq(1).all(), tag
            b = remote.groupby(IDX).sum(numeric_only=True)
            for arms, col, width in [
                (["V", "incV", "direct", "matched"], "live", 8),
                (["dense", "sparse", "K11", "DU"], "changed", 8),
                (
                    [
                        "joint",
                        "final",
                        "copyID",
                        "tiles",
                        "fullID",
                        "list",
                        "listH",
                        "sorted",
                        "sortedH",
                        "top2",
                        "top4",
                        "top4C",
                        "top4H",
                        "top4HC",
                        "finalC",
                    ],
                    "changed",
                    4,
                ),
            ]:
                v = b.loc[b.index.get_level_values("method").isin(arms), col]
                assert v.mul(width).eq(payload.reindex(v.index)).all(), (tag, arms)
                sent += len(v)
            assert sent == len(b), tag
        summaries.append(
            dict(
                source=group,
                record=tag,
                rows=len(a),
                initial=len(first),
                suspect=len(bad),
                checked_payloads=sent,
                wrong_payloads=0,
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summaries)
    err = pd.concat(residual, ignore_index=True)
    save(s, out / "reset_census.csv")
    save(err, out / "reset_exceptions.csv")
    print(s.groupby("source").sum(numeric_only=True).to_string())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, default=BASE / "reset")
    parser.add_argument("--out", type=Path, default=BASE / "derived")
    parser.add_argument("--regression-only", action="store_true")
    opt = parser.parse_args()
    if not opt.regression_only:
        census(opt.out)
    regression(opt.batch, opt.out)
