"""Independent GPU reruns of legacy snapshots. Do not mix with the paper samples."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse, hashlib, gzip
import pandas as pd
from _root import R
from major_stats import save

sys.path.insert(0, str(R("experiments")))
from sources import ORIGINAL, PUBLISHED, receipt, read_sources

BASE = Path(R("results/baselines/major/replay"))
OLD = Path(R("results/baselines/revision"))
TIMING = {
    "ms",
    "seed_ms",
    "raster",
    "pack",
    "d2h",
    "h2d",
    "decode",
    "merge",
    "build",
    "query",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root=BASE):
    res = []
    drift = []

    def exact(a, b):
        assert sha(a) == sha(b), (a, b)

    for name in ("stress.csv", "stress.log", "by_projection.csv", "sources.sha256"):
        exact(root / "near" / name, Path(R("results/baselines/major/near")) / name)
    for name in ("parallel", "revision"):
        rerun = root / name
        saved = OLD / "parallel" if name == "parallel" else OLD
        assert rerun.is_dir(), rerun
        checks = [
            r.split()[0] for r in (saved / "sources.sha256").read_text().splitlines()
        ]
        assert checks == [
            r.split()[0] for r in (rerun / "sources.sha256").read_text().splitlines()
        ]
        for f in (
            ["trace.csv", "cases.txt"]
            if name == "parallel"
            else ["trace.csv", "dwell.txt", "balance.txt", "space.txt"]
        ):
            exact(saved / f, rerun / f)
        if name == "revision":
            # The legacy DUMP switch emits three raw reference frames for each
            # of nine views. Only one view was archived in the original study.
            expected = {
                line.split()[0] + str(i) + ".rgba.gz"
                for line in (saved / "space.txt").read_text().splitlines()
                if line
                for i in (0, 10, 20)
            }
            assert {f.name for f in rerun.glob("*.rgba.gz")} == expected
            for path in rerun.glob("*.rgba.gz"):
                frame = gzip.decompress(path.read_bytes())
                assert len(frame) == 1920 * 1080 * 4
                if (saved / path.name).exists():
                    assert frame == gzip.decompress((saved / path.name).read_bytes())
            assert len(list(saved.glob("*.rgba.gz"))) == 3
        batches = (
            ["parallel"]
            if name == "parallel"
            else "regis dgm dwell row layer two one balance".split()
        )
        for b in batches:
            for ext in (".csv.gz", ".audit.gz", ".wall"):
                p = b + ext
                wall = ext == ".wall"

                def read(t):
                    if wall:
                        x = pd.read_csv(t / p, names=["trace", "round", "method", "ms"])
                    else:
                        x = pd.read_csv(t / p)
                    assert x.notna().all().all()
                    if "wrong" in x:
                        assert x.wrong.eq(0).all() and x.mask_errors.eq(0).all()
                    return x

                a, c = read(saved), read(rerun)
                assert a.columns.equals(c.columns)
                columns = [i for i in a.columns if i not in TIMING]
                # Keep all original values. Only the known first-frame diagnostic
                # can differ. A change to any other entry is a verification failure.
                drifted = 0
                fixed = columns
                if ext == ".audit.gz":
                    fixed = [x for x in columns if x != "changed"]
                    mask = a.changed.ne(c.changed)
                    drifted = int(mask.sum())
                    assert not (mask & a.frame.ne(0)).any(), p
                    assert not (mask & a.method.eq("final") & a.gpu.ne(0)).any(), p
                    for i in a.index[mask]:
                        drift.append(
                            dict(
                                batch=name,
                                record=p,
                                trace=a.at[i, "trace"],
                                method=a.at[i, "method"],
                                frame=a.at[i, "frame"],
                                gpu=a.at[i, "gpu"],
                                expected=a.at[i, "live"],
                                original_changed=a.at[i, "changed"],
                                replay_changed=c.at[i, "changed"],
                            )
                        )
                pd.testing.assert_frame_equal(a[fixed], c[fixed], check_exact=True)
                res.append(
                    dict(
                        batch=name,
                        record=p,
                        rows=len(a),
                        nontime_fields=len(columns),
                        differing_nontime_values=drifted,
                        original_sha256=sha(saved / p),
                        replay_sha256=sha(rerun / p),
                    )
                )
    print(
        "Non-timing differences:",
        len(drift),
        "initial-frame changed counters. Other non-time fields match.",
    )
    return pd.DataFrame(res), pd.DataFrame(drift)


def checksums(root):
    items = {}
    for f in sorted(root.rglob("*")):
        if f.is_file() and f != root / "checksums.sha256":
            if f.name == PUBLISHED:
                sealed = receipt(f.parent)["original_sha256"]
                read_sources(f.parent, sealed)
                items[f.with_name(ORIGINAL)] = sealed
            else:
                items[f] = sha(f)
    return "".join(
        items[f] + "  " + str(f.relative_to(root)) + "\n" for f in sorted(items)
    )


def run(write=False):
    df, discrepancies = verify()
    if write:
        save(df, BASE / "comparison.csv")
        save(discrepancies, BASE / "first_frame.csv")
        (BASE / "checksums.sha256").write_text(checksums(BASE))
    pd.testing.assert_frame_equal(
        df, pd.read_csv(BASE / "comparison.csv"), check_exact=True
    )
    pd.testing.assert_frame_equal(
        discrepancies, pd.read_csv(BASE / "first_frame.csv"), check_exact=True
    )
    assert (BASE / "checksums.sha256").read_text() == checksums(BASE)
    print(df.groupby("batch").rows.sum().to_dict())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use Python without -O")
    args = argparse.ArgumentParser()
    args.add_argument("--write", action="store_true")
    run(args.parse_args().write)
