"""Reproduce the Chapter 4 supplementary tables from validated blocks and users."""

import argparse
import json
import random
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import median

CH4 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CH4 / "tests" / "supplement"))
sys.path.insert(0, str(CH4 / "analysis" / "model-library-31"))

import capacity
import rolling_report as original
import verify_migration
import verify_study as v
from replay import check, d, percentile, rounded
from verify_rolling import verify

FEEDBACK = "feedback75"
STUDIES = [FEEDBACK, *d.PROTOCOLS, "migration"]


def load(study, partial=None):
    if study == FEEDBACK:
        if partial:
            config = json.loads((partial[0] / "config.json").read_text())
            fields = ("layout", "first_seed", "seeds", "steps", "modes", "policies")
            check(
                tuple(config[k] for k in fields) == original.CASES[study],
                "feedback design",
            )
            rows = []
            for folder in partial:
                first = config["first_seed"] + len(rows) // 3
                expected = {**config, "first_seed": first, "seeds": 87061 - first}
                check(
                    json.loads((folder / "config.json").read_text()) == expected,
                    "different continuation",
                )
                for name in ("sessions.csv", *(f"{g}.inventory.csv" for g in d.GPUS)):
                    check(
                        d.digest(folder / name) == d.digest(partial[0] / name),
                        "different inventory",
                    )
                if not d.read(folder / "blocks.csv"):
                    continue
                part, _ = verify(folder, partial=True)
                rows.extend(part[: len(part) // 3 * 3])
            check(len(rows) >= 3, "no complete triplet")
            return rows
        items = d.catalog()[:31]
        return original.checked(study, items, d.main_costs())
    check(not partial, "only feedback75 has a provisional report")
    folder = d.RESULTS / study
    v.check_hashes(folder)
    check(
        json.loads((folder / "config.json").read_text())["study"] == study,
        "wrong study",
    )
    if study == "migration":
        return verify_migration.compact(folder)
    if study in ("fine", "boundary", "capacity"):
        config = json.loads((folder / "config.json").read_text())
        check(capacity.select(study) == config["sizes"], "capacity selection changed")
    return v.compact(folder)


def condition(study, r):
    if study == "migration":
        return (int(r["duration"]),), r["transfer"]
    setting = (
        r["mode"],
        r.get("workload", "d15"),
        int(r.get("users", 62)),
        int(r.get("margin", 6)),
    )
    policy = r["policy"]
    if r.get("profile", d.BASE) != d.BASE:
        policy = "rolling_" + r["profile"]
    return setting, policy


def labels(study, setting):
    if study == "migration":
        return {"duration": setting[0]}
    return dict(zip(("mode", "workload", "users", "margin"), setting, strict=True))


def aggregate(study, rows, partial=False):
    passed = sum(int(r["users_over_1pct"]) == 0 for r in rows)
    metrics = {
        "runs": len(rows),
        "passed": passed,
        "frames": sum(int(r["frames"]) for r in rows),
        "late": sum(int(r["late"]) for r in rows),
        "worst_late": max(int(r["worst_late"]) for r in rows),
        "max_streak": max(int(r["max_streak"]) for r in rows),
        "over_limit": sum(int(r["users_over_1pct"]) for r in rows),
        "max_ms": max(float(r["max_ms"]) for r in rows),
    }
    if study in (FEEDBACK, "capacity", "margin-long") and not partial:
        metrics["lower_95"] = original.lower_bound(passed, len(rows))
    for k in (
        "service_ms",
        "max_worker_ms",
        "busy_cv",
        "mean_ms",
        "p99_ms",
        "start_p99_ms",
        "update_p99_ms",
        "decision_p99_ms",
    ):
        if k in rows[0]:
            metrics[k] = median(float(r[k]) for r in rows)
    for k in (
        "starts",
        "start_late",
        "table_frames",
        "builds",
        "deferred",
        "complete",
        "unpaid",
        "pre_late",
        "background_late",
        "hot_late",
        "tail_late",
        "moved_frames",
    ):
        if k in rows[0]:
            metrics[k] = sum(int(r[k]) for r in rows)
    if study == "duration":
        metrics["unpaid_pct"] = (
            100 * metrics["unpaid"] / metrics["complete"] if metrics["complete"] else ""
        )
    if study == "migration":
        for k in (
            "transferred_bytes",
            "upload_ms",
            "publish_ms",
            "acquire_ms",
            "release_ms",
        ):
            values = [float(r[k]) for r in rows if r[k] != ""]
            metrics[k] = median(values) if values else ""
        metrics["published"] = sum(r["publish_ms"] != "" for r in rows)
        metrics["acquired"] = sum(r["acquire_ms"] != "" for r in rows)
    return rounded(metrics)


@lru_cache(maxsize=4)
def draws(n):
    rng = random.Random(20270103)
    return [rng.choices(range(n), k=n) for _ in range(10_000)]


def effect(before, after, partial):
    check(
        len(before) == len(after)
        and all(a["seed"] == b["seed"] for a, b in zip(before, after)),
        "unpaired comparison",
    )
    base = [float(r["service_ms"]) for r in before]
    variant = [float(r["service_ms"]) for r in after]
    delta = [float(b["p99_ms"]) - float(a["p99_ms"]) for a, b in zip(before, after)]
    metrics = {
        "pairs": len(before),
        "saving_pct": 100 * (1 - median(variant) / median(base)),
        "saved_pairs": sum(y < x for x, y in zip(base, variant)),
        "p99_delta_ms": median(delta),
        "p99_up_pairs": sum(x > 0 for x in delta),
    }
    if not partial:
        savings, shifts = [], []
        for sample in draws(len(before)):
            savings.append(
                100
                * (
                    1
                    - median(variant[i] for i in sample)
                    / median(base[i] for i in sample)
                )
            )
            shifts.append(median(delta[i] for i in sample))
        for name, array in (("saving", savings), ("p99", shifts)):
            metrics[name + "_lo"] = percentile(array, 0.025)
            metrics[name + "_hi"] = percentile(array, 0.975)
    if "background_late" in before[0]:
        for k in ("background_late", "hot_late", "tail_late"):
            metrics[k + "_delta"] = sum(
                int(b[k]) - int(a[k]) for a, b in zip(before, after)
            )
    return rounded(metrics)


def pairs(study):
    if study == "migration":
        return [("static", p) for p in ("ready", "bulk", "paced")]
    if study in ("margin", "margin-long"):
        return [("rolling", "no_feedback")]
    if study == FEEDBACK:
        return [("immediate", "rolling"), ("rolling", "no_feedback")]
    comparisons = [("key", "rolling"), ("immediate", "rolling")]
    if study in d.FAMILIES:
        comparisons += [("rolling", "rolling_" + p) for p in ("source", "short")]
    return comparisons


def breakdown(study, rows, per_model=False):
    """Report the same-path estimation errors and separate the catalog cohorts."""
    folder = d.RESULTS / study
    sessions = d.read(folder / "sessions.csv")
    users = d.read(folder / "users.csv.gz")
    grouped = defaultdict(list)
    for row, (_, block) in zip(rows, groupby(users, lambda u: u["block"]), strict=True):
        setting, policy = condition(study, row)
        for u in block:
            sid = int(u["session"])
            i = int(sessions[sid]["model"])
            cohort = "single" if d.is_single(i) else "multi"
            role = "arrival" if row["workload"] == "wave" and sid >= 130 else "resident"
            model = d.catalog()[i]["model"] if per_model else ""
            grouped[setting, policy, cohort, role, model].append(u)
    for (setting, policy, cohort, role, model), samples in sorted(grouped.items()):
        n = sum(int(r["frames"]) for r in samples)
        yield rounded(
            {
                **labels(study, setting),
                "policy": policy,
                "cohort": cohort,
                "role": role,
                **({"model": model} if per_model else {}),
                "sessions": len(samples),
                "frames": n,
                "late": sum(int(u["late"]) for u in samples),
                "over_limit": sum(
                    100 * int(u["late"]) > int(u["frames"]) for u in samples
                ),
                "worst_late": max(int(u["late"]) for u in samples),
                "worst_p99_ms": max(float(u["p99_ms"]) for u in samples),
                "mean_response_ms": sum(float(r["response_ms"]) for r in samples) / n,
                "mean_service_ms": sum(float(r["service_ms"]) for r in samples) / n,
                **{
                    p + "_mae_ms": sum(float(r[p + "_abs_ms"]) for r in samples) / n
                    for p in ("source", "short", d.BASE)
                },
            }
        )


def first_attempts(rows, path):
    """A missing policy block counts as a failure. Later policies still get a first attempt."""
    earlier = {}
    if path.exists():
        for r in d.read(path):
            key = int(r["seed"]), r["mode"], r["policy"]
            check(len(r["source_index"]) == 64, "invalid source manifest")
            complete = r["status"] == "complete"
            if complete:
                check(
                    len(r["sha256"]) == 64
                    and 0 <= int(r["users_over_1pct"]) <= int(r["late"]),
                    "missing outcome",
                )
            else:
                check(
                    r["status"] == "incomplete"
                    and not r["sha256"]
                    and not r["late"]
                    and not r["users_over_1pct"],
                    "invalid interrupted block",
                )
            earlier.setdefault(key, r)
    outcomes = defaultdict(list)
    for r in rows:
        key = int(r["seed"]), r["mode"], r["policy"]
        first = earlier.pop(key, r)
        outcomes[r["policy"]].append(
            None
            if first.get("status") == "incomplete"
            else not int(first["users_over_1pct"])
        )
    check(not earlier, "unknown first attempt")
    for policy, values in sorted(outcomes.items()):
        passed = values.count(True)
        yield {
            "policy": policy,
            "runs": len(values),
            "incomplete": values.count(None),
            "passed": passed,
            "lower_95": round(original.lower_bound(passed, len(values)), 6),
        }


def break_even():
    """Price a full segment and its suffix using the frozen calibration alone."""
    prices = list(d.parameters("duration").values())
    for n in (5, 15, 30, 90):
        yield {
            "frames": n,
            "models": len(prices),
            "profitable_first": sum(
                b + (n - 1) * u > build + (n - 1) * query
                for b, u, build, query in prices
            ),
            "profitable_second": sum(
                (n - 1) * u > build + (n - 2) * query for _, u, build, query in prices
            ),
        }


def tables(study, rows, partial=False):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key, policy = condition(study, r)
        groups[key][policy].append(r)
    summaries, comparisons = [], []
    for key, policies in sorted(groups.items()):
        for p, samples in sorted(policies.items()):
            samples.sort(key=lambda r: int(r["seed"]))
            check(
                len({int(r["seed"]) for r in samples}) == len(samples), "repeated seed"
            )
            summaries.append(
                {
                    **labels(study, key),
                    "policy": p,
                    **aggregate(study, samples, partial),
                }
            )
        for a, b in pairs(study):
            comparisons.append(
                {
                    **labels(study, key),
                    "baseline": a,
                    "variant": b,
                    **effect(policies[a], policies[b], partial),
                }
            )
    result = {"conditions": summaries, "comparisons": comparisons}
    if study == "duration":
        result["break_even"] = list(break_even())
    if study == FEEDBACK and not partial:
        result["first_attempts"] = list(
            first_attempts(rows, original.ROOT / study / "attempts.csv")
        )
    if study in d.FAMILIES:
        result["cohorts"] = list(breakdown(study, rows))
        result["models"] = list(breakdown(study, rows, per_model=True))
    if study == "migration":
        idle = d.read(d.RESULTS / study / "2.probe.csv")[1:]
        result["idle"] = [
            rounded(
                {
                    k: median(float(r[k]) for r in idle)
                    for k in ("allocate_ms", "upload_ms", "check_ms", "ready_ms")
                }
            )
        ]
    return result


def main(args):
    rows = load(args.study, args.partial)
    result = tables(args.study, rows, bool(args.partial))
    if args.partial:
        print("Interim only. Complete triplets through seed", rows[-1]["seed"])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    for label, records in result.items():
        data = v.csv_bytes(records)
        if args.out:
            v.store(args.out / f"{label}.csv", data)
        print(label)
        print(data.decode(), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=STUDIES)
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--partial",
        nargs="+",
        type=Path,
        help="replay complete feedback triplets without inference",
    )
    main(cli.parse_args())
