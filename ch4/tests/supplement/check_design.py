"""Check the supplementary design and every available portable result on CPU."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis" / "supplement"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "supplement"))

import capacity
import feedback_ticks
import migration as m
import report
import session_tails
from replay import check, d, payback


def inputs():
    # Q1 preserves editing semantics while the projection changes at a different rate.
    series = {f"newQ1d{n}": [] for n in (5, 15, 30, 90)}
    with d.TRACE.open() as stream:
        for fields in csv.reader(stream):
            if fields[0] in series and fields[1] == "W6":
                series[fields[0]].append(fields)
    base = series["newQ1d15"]
    for name, rows in series.items():
        width = int(name.split("d")[-1])
        check(len(rows) == d.FRAMES, "unexpected duration trace")
        for t, (a, b) in enumerate(zip(rows, base, strict=True)):
            check(int(a[2]) == t and a[7:11] == b[7:11], "different edits")
            check(a[6] == base[t // width % 2 * d.LENGTH][6], "projection")
    check(len(d.catalog_costs()) == 260, "P1 coverage")
    check(
        len(d.targets("cross")) == 29 and len(d.targets("basin")) == 13,
        "holdout counts",
    )
    for study in d.FAMILIES:
        for i in d.targets(study):
            if study == "catalog" and not d.is_single(i):
                continue
            donors = d.donors(study, i)
            check(i not in donors and all(d.disjoint(i, j) for j in donors), "leakage")
            if study != "catalog":
                check(not set(donors).intersection(d.targets(study)), "target donor")
            for profile in (d.BASE, "short", "source"):
                rates = d.parameters(study)[profile, i]
                check(len(rates) == 4 and min(rates) > 0, "missing profile")


def protocols():
    for name, expected in (
        ("duration", 900),
        ("margin", 400),
        ("margin-long", 200),
        ("coarse", 270),
        ("catalog", 600),
        ("cross", 200),
        ("basin", 200),
    ):
        config = d.protocol(name)
        trials = list(d.trials(config))
        check(
            len(set(trials)) == len(trials) == expected, "missing or duplicated trial"
        )
        roster = d.bindings(config)
        check(len(roster) == max(config["sizes"]), "private session count")
        for trial in trials:
            segments = d.lengths(trial)
            check(sum(segments) == 180 and len(segments) % 2 == 0, "view continuity")
            if trial.workload == "variable":
                check(
                    sorted(segments) == [5] * 9 + [15, 30, 90],
                    "mixed view distribution",
                )
            visits = d.visits(config, trial)
            check(len(visits) == trial.users, "visit count")
            if trial.workload == "wave":
                check(
                    all(
                        0 < v.start <= 90 and v.stop - v.start == 90
                        for v in visits[130:]
                    ),
                    "arrival history",
                )
            if name == "duration" and trial.workload == "d15":
                check(
                    [v.shift for v in visits]
                    == d.phases(trial.seed, trial.mode, trial.users),
                    "changed matched baseline",
                )
    check(
        len(m.roster()) == 104 and len(m.copies(m.roster())) == 112, "migration roster"
    )
    check(len(set(m.jobs(m.protocol()))) == 400, "migration pairs")


def capacity_prefix():
    config = d.protocol("coarse")
    roster = d.bindings(config)
    for n in d.COARSE:
        check(
            d.bindings(d.protocol("fine", [n])) == roster[:n], "changed roster prefix"
        )
    for seed in range(89001, 89011):
        full = d.visits(config, d.Trial(seed, "sync75", max(d.COARSE)))
        for n in d.COARSE:
            check(
                full[:n] == d.visits(config, d.Trial(seed, "sync75", n)), "phase prefix"
            )
    # Include a failure below a passing point to catch a stop-at-first-failure scan.
    test = [
        {
            "seed": t.seed,
            "users": t.users,
            "policy": t.policy,
            "users_over_1pct": int(t.users == 78 or t.users > 94),
        }
        for t in d.trials(config)
    ]
    check(set(capacity.highest(test).values()) == {94}, "nonmonotone scan")
    check(capacity.fine_points(test) == [*range(90, 94), *range(95, 110)], "fine grid")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--require-complete",
        action="store_true",
        help="require every formal batch including the three-policy long run",
    )
    args = cli.parse_args()
    archives = {name: d.RESULTS / name for name in report.STUDIES}
    archives[report.FEEDBACK] = report.original.ROOT / report.FEEDBACK
    missing = [name for name, folder in archives.items() if not folder.is_dir()]
    if missing:
        print("Outstanding formal batches", ", ".join(missing), flush=True)
        if args.require_complete:
            sys.exit(1)
    inputs()
    protocols()
    capacity_prefix()
    # With a two-frame phase, the first and last views are only partly observed.
    check(
        payback([1] * 180, [1] * 180, [(0, 2), (4, 1), (178, 0)], 2, [5] * 36)
        == (1, 1),
        "censored or equal-cost view",
    )
    print(
        "Verified supplementary traces, calibration, paired workloads and capacity selection"
    )
    for study, folder in archives.items():
        if folder.is_dir():
            rows = report.load(study)
            if study == report.FEEDBACK:
                list(report.first_attempts(rows, folder / "attempts.csv"))
                if feedback_ticks.OUT.is_dir():
                    feedback_ticks.verify(feedback_ticks.OUT, folder)
                if session_tails.TARGET.is_dir():
                    report.v.check_hashes(session_tails.TARGET)
                    session_tails.verify(session_tails.TARGET)
            print(
                study,
                len(rows),
                "blocks",
                sum(int(r["frames"]) for r in rows),
                "frames",
            )
