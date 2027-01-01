"""Score calibration transfer on historical Q1 uniform-policy pairs, without a scheduler."""

import argparse
import csv
import gzip
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "supplement"))

import verify_study as v
from replay import check, d, rounded

TARGET = d.RESULTS / "transfer-replay"
POLICIES = ("count_key", "count_table")
REPEATS = {(j, mode) for j in range(3) for mode in ("mixed", "together")}


def extract(folder):
    """First run the original checker over all 36 blocks. Retain the 12 uniform blocks."""
    paths = ["bindings.csv.gz", "summary.csv"]
    for g in d.GPUS:
        paths.extend(
            f"{g}.{k}.csv" + (".gz" if k == "frames" else "")
            for k in ("inventory", "memory", "frames")
        )
    paths.extend(
        name.name for name in d.CALIBRATION.iterdir() if name.name != "SHA256SUMS"
    )
    hashes = v.checksums(folder, sorted(paths))
    for f in d.CALIBRATION.iterdir():
        if f.name != "SHA256SUMS":
            check(d.digest(f) == d.digest(folder / f.name), "unmatched calibration")
    check((folder / "summary.csv").is_file(), "missing original summary")
    subprocess.run(
        [sys.executable, "-B", d.CATALOG.parent / "verify.py", folder],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    bindings = {
        (int(r["block"]), int(r["user"])): r
        for r in d.read(folder / "bindings.csv.gz")
        if r["policy"] in POLICIES
    }
    service = defaultdict(list)
    for g in d.GPUS:
        with gzip.open(folder / f"{g}.frames.csv.gz", "rt") as stream:
            for r in csv.DictReader(stream):
                key = int(r["block"]), int(r["user"])
                if key not in bindings:
                    continue
                binding = bindings[key]
                check(
                    binding["gpu"] == str(g) and binding["method"] == r["method"],
                    "binding",
                )
                start = int(r["input"]) % d.LENGTH == 0
                service[key, start].append(
                    round(1e6 * (float(r["end_ms"]) - float(r["start_ms"])))
                )
    records = []
    for key, row in sorted(bindings.items()):
        first, update = service[key, True], service[key, False]
        check(len(first) == 12 and len(update) == 168, "incomplete Q1")
        records.append({**row, "start_ns": sum(first), "update_ns": sum(update)})
    check(hashes == v.checksums(folder, sorted(paths)), "input changed during replay")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        (stage / "raw.sha256").write_text(hashes)
        (stage / "summary.csv").write_bytes((folder / "summary.csv").read_bytes())
        (stage / "service.csv.gz").write_bytes(
            gzip.compress(v.csv_bytes(records), mtime=0)
        )
        costs(stage)
        v.archive(stage, TARGET, ["service.csv.gz", "raw.sha256", "summary.csv"])


def uniform(folder=TARGET):
    return [
        r
        for r in d.read(folder / "summary.csv")
        if r["subset"] == "all" and r["policy"] in POLICIES
    ]


def latency():
    rows = uniform()
    for mode in ("mixed", "together"):
        for policy in POLICIES:
            samples = [r for r in rows if r["mode"] == mode and r["policy"] == policy]
            yield rounded(
                {
                    "mode": mode,
                    "policy": policy,
                    "runs": len(samples),
                    "passed": sum(int(r["users_above_1pct"]) == 0 for r in samples),
                    "late": sum(int(r["late_60"]) for r in samples),
                    "p99_ms": median(float(r["p99_ms"]) for r in samples),
                    "service_ms": median(float(r["service_ms"]) for r in samples),
                }
            )


def costs(folder=TARGET):
    if folder == TARGET:
        v.check_hashes(folder)
    check(
        v.checksums(folder, ["summary.csv"]).strip()
        in (folder / "raw.sha256").read_text().splitlines(),
        "changed historical summary",
    )
    mapping = d.placement(d.catalog())
    seen, pairs, blocks = set(), {}, {}
    observations = defaultdict(list)
    totals = defaultdict(int)
    for r in d.read(folder / "service.csv.gz"):
        i = int(r["user"])
        rep, mode = int(r["round"]), r["mode"]
        j = POLICIES.index(r["policy"])
        block = int(r["block"])
        key = rep, mode, i
        check(
            (rep, mode) in REPEATS
            and (key, j) not in seen
            and r["method"] == d.METHODS[j],
            "unmatched policy",
        )
        seen.add((key, j))
        check(blocks.setdefault((rep, mode, j), block) == block, "multiple blocks")
        binding = int(r["gpu"]), int(r["shift"])
        check(
            binding[0] in mapping[i]
            and 0 <= binding[1] < (1 if mode == "together" else d.LENGTH)
            and pairs.setdefault(key, binding) == binding,
            "different device or input phase",
        )
        for t, (field, n) in enumerate((("start_ns", 12), ("update_ns", 168))):
            ns = int(r[field])
            check(ns > 0, "missing service time")
            observations[i, 2 * j + t].append(ns / (1e6 * n))
            totals[block] += ns
    check(
        len(seen) == len(REPEATS) * 2 * 130 and len(set(blocks.values())) == 12,
        "pair count",
    )
    for r in uniform(folder):
        key = int(r["round"]), r["mode"], POLICIES.index(r["policy"])
        block = int(r["block"])
        check(
            blocks.pop(key) == block
            and int(r["frames"]) == 130 * 180
            and abs(totals[block] / 1e6 - float(r["service_ms"])) < 1e-6,
            "Q1 service total",
        )
    check(not blocks, "missing uniform blocks")
    return {i: tuple(mean(observations[i, j]) for j in range(4)) for i in range(130)}


def per_view(c):
    return [c[j] + (d.LENGTH - 1) * c[j + 1] for j in (0, 2)]


def compare(observed):
    for study in d.FAMILIES:
        models = [i for i in d.targets(study) if study != "catalog" or d.is_single(i)]
        prices = d.parameters(study)
        for profile in ("source", "short", d.BASE):
            errors = [[] for _ in range(4)]
            best = chosen = 0.0
            correct = predicted_tables = observed_tables = 0
            for i in models:
                estimate = prices[profile, i]
                truth = observed[i]
                for k, err in enumerate(errors):
                    err.append(abs(estimate[k] - truth[k]))
                key, table = per_view(estimate)
                actual = per_view(truth)
                use = int(table < key)
                observed_tables += int(actual[1] < actual[0])
                predicted_tables += use
                correct += int(actual[use] == min(actual))
                best += min(actual)
                chosen += actual[use]
            yield rounded(
                {
                    "study": study,
                    "profile": profile,
                    "models": len(models),
                    "mae4_ms": mean(mean(x) for x in errors),
                    **{
                        name + "_mae_ms": mean(e)
                        for name, e in zip(
                            ("key_start", "key_update", "table_start", "table_update"),
                            errors,
                            strict=True,
                        )
                    },
                    "observed_tables": observed_tables,
                    "predicted_tables": predicted_tables,
                    "correct": correct,
                    "excess_pct": 100 * (chosen / best - 1),
                }
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--extract", type=Path, help="directory with the original 130-model logs"
    )
    args = cli.parse_args()
    if args.extract:
        extract(args.extract)
    print(v.csv_bytes(list(compare(costs()))).decode(), end="")
    print(v.csv_bytes(list(latency())).decode(), end="")
