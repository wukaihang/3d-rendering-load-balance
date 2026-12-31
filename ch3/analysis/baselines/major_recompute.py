"""One-way, CPU-only reduction. Reads immutable archives, writes a new directory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _root import R

import argparse, shutil, subprocess, sys
import pandas as pd
import major_stats, major_states, major_policy, major_arch, major_inventory, major_diagnostics, major_bounds
from major_freeze import verify as check_historical

ROOT = Path(R("results/baselines/major"))
SRC = Path(R("analysis/baselines"))


def call(script, *args):
    subprocess.run([sys.executable, str(SRC / script), *map(str, args)], check=True)


def equal_csv(actual, expected):
    if actual.read_bytes() != expected.read_bytes():
        a, b = pd.read_csv(actual), pd.read_csv(expected)
        assert a.columns.equals(b.columns), (actual, expected)
        # Permit small differences in floating derived statistics across libraries.
        # Keep all integer counters and identifiers exact.
        fixed = [
            c
            for c in b
            if pd.api.types.is_integer_dtype(b[c])
            or not pd.api.types.is_numeric_dtype(b[c])
        ]
        pd.testing.assert_frame_equal(
            a[fixed], b[fixed], check_dtype=False, check_exact=True
        )
        pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1.0e-7, atol=1.0e-8)


def main(out, partial=False):
    if not __debug__:
        raise SystemExit("use Python without -O so validation remains enabled")
    out.mkdir(parents=True, exist_ok=False)
    check_historical()
    # The historic reduction program writes in-place. Give it only a copy.
    old = out / "revision"
    shutil.copytree(R("results/baselines/revision"), old)
    for name in "rounds event_latency pairs per_gpu stages summary reverse rotations history scaling tile_counts".split():
        (old / (name + ".csv")).unlink(missing_ok=True)
    call("revision_exhaustive.py")
    call("coord_stats.py", R("results/baselines/coord"), out / "coord")
    call("revision_stats.py", old)
    for name in "rounds event_latency pairs per_gpu stages summary reverse rotations history scaling tile_counts".split():
        equal_csv(
            old / (name + ".csv"), Path(R("results/baselines/revision")) / (name + ".csv")
        )
    for name in "rounds pairs summary factorial".split():
        equal_csv(
            out / "coord" / (name + ".csv"),
            Path(R("results/baselines/coord")) / (name + ".csv"),
        )
    call("major_history.py", "--out", out / "history")
    for name in "dwell space main".split():
        equal_csv(out / "history" / (name + ".csv"), ROOT / "history" / (name + ".csv"))
    d = out / "derived"
    state = d / "state"
    state.mkdir(parents=True)
    for entry in "m4 m2 m5 m6 m8 transfer direct sens top arch policy isolate bounds geo height unseen normals query query4k geoquery georepeat geoseq".split():
        folder = ROOT / entry
        if not (folder / "checksums.sha256").exists():
            if partial:
                continue
            raise FileNotFoundError(folder / "checksums.sha256")
        if entry == "arch":
            major_arch.reduce(folder, d / entry)
        elif entry == "policy":
            major_policy.reduce(folder, d / entry)
        else:
            major_stats.reduce(folder, d / entry)
        if entry in ("query", "query4k", "geoquery", "georepeat", "geoseq"):
            import major_query

            major_query.reduce(folder, d / entry)
        if entry == "bounds":
            major_bounds.reduce(folder, d / entry)
        if entry in ("height", "unseen", "normals"):
            import major_height

            major_height.run(
                folder,
                d / entry,
                {"height": "parallel", "unseen": "height", "normals": "normals"}[entry],
            )
            if entry == "unseen":
                equal_csv(d / "height/forecast.csv", folder / "forecast.csv")
    call("major_layout.py", d / "m8")
    major_states.historical(state)
    for entry, tag in [
        ("m2", "parallel"),
        ("m5", "held"),
        ("m6", "hd"),
        ("m6", "uhd"),
        ("transfer", "transfer"),
    ]:
        major_states.audit(ROOT / entry, tag, state)
    major_states.fit(d / "m2/summary.csv", state)
    equal_csv(state / "training.csv", ROOT / "policy/training.csv")
    for batch, target in [("m5", state), ("transfer", d / "transfer")]:
        frozen = ROOT / batch / "forecast.csv"
        equal_csv(state / "forecast.csv", frozen)
        major_states.validate(d / batch / "summary.csv", frozen, target)
    if (d / "geo/summary.csv").exists():
        from major_geometrics import evaluate

        evaluate(ROOT / "geo", d / "geo")
    if not partial or (ROOT / "equality/checksums.sha256").exists():
        import major_equivalence

        major_equivalence.verify(ROOT / "equality", d / "equality.csv")
    major_diagnostics.boundary(ROOT, d)
    major_diagnostics.latency(d)
    major_diagnostics.sensitivity(ROOT, d)
    major_diagnostics.bounded(ROOT, d)
    major_diagnostics.isolate(ROOT, d)
    major_inventory.compute(d)
    if not partial or (ROOT / "reset/checksums.sha256").is_file():
        import major_reset

        major_reset.census(d)
        major_reset.regression(ROOT / "reset", d)
    checked = 0
    for target in sorted(d.rglob("*.csv")):
        saved = ROOT / "derived" / target.relative_to(d)
        if partial and (not saved.exists() or saved.name == "inputs.csv"):
            continue
        equal_csv(target, saved)
        checked += 1
    if not partial:
        assert {p.relative_to(d) for p in d.rglob("*.csv")} == {
            p.relative_to(ROOT / "derived") for p in (ROOT / "derived").rglob("*.csv")
        }
        call("major_tables.py")
        subprocess.run(
            [sys.executable, str(R("..") / "tools/paper/manuscript.py"), "--check"],
            check=True,
        )
    print("Matched", checked, "derived CSV files and all historical reduction tables")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="new output directory (must not exist)")
    ap.add_argument(
        "--partial",
        action="store_true",
        help="development only, skip unfinished extensions",
    )
    opt = ap.parse_args()
    main(opt.out, opt.partial)
