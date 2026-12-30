"""从冻结的 E2 相机与四卡标定生成开发日程。"""

import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

from pressure import CASES, PERIOD, background_jobs
from rehearse import requests

BURSTS = {name: (count, duration, irregular) for name, count, duration, irregular in CASES}
SCENARIOS = [*BURSTS, "aligned", "spread", "allnew"]
HOT = ["pin", "stay", "move", "greedy", "fixed2", "fixed4", "fixed8", "history", "credit"]
COLD = [
    "pin",
    "stay",
    "move",
    "fixed4",
    "credit",
    "recover_pin",
    "recover_credit",
    "bounded_pin",
    "delay_pin",
    "light",
    "direct_pin",
]


def costs_from_samples(path):
    with path.open() as f:
        samples = list(csv.DictReader(f))
    out = []
    for zoom in ("1", "4"):
        series = defaultdict(list)
        for row in samples:
            if row["zoom"] != zoom or row["condition"] == "ring":
                continue
            action = row["action"]
            if action in ("B1", "B4", "B8"):
                action = "A"
            series[action].append(float(row["ms"]))
        out.append([median(series[key]) for key in ("H", "V", "B", "A", "R", "L0", "L1")])
    # Match the external load to the actual camera. The two models have different visible areas.
    frame = 64 if path.parent.name == "REGIS" else 100
    direct = [
        float(row["ms"])
        for row in samples
        if row["trace"] == "s1d180v213" and int(row["frame"]) == frame and row["action"] == "V"
    ]
    if len(direct) != 4:
        raise ValueError("缺少背景任务的逐卡标定")
    return out, frame, median(direct)


def schedule(traces, users, seed, scenario, budget, background_frame):
    hot = scenario in BURSTS
    group = {k: v for k, v in traces.items() if not hot or v[-1]["epoch"] == 1}
    jobs, names = requests(
        group, users, False, seed, 60, all_new=scenario == "allnew", spread=scenario == "spread"
    )
    index = {name: i for i, name in enumerate(sorted(traces))}
    # Balance the number of tables on the four cards without looking at future arrivals.
    homes = {}
    if hot:
        for zoom in ("s1", "s4"):
            group_users = [i for i, trace in enumerate(names) if trace.startswith(zoom)]
            Random(f"{zoom}-{seed}").shuffle(group_users)
            homes.update({user: i % 4 for i, user in enumerate(group_users)})
    rows = []
    for r in jobs:
        user, frame = r["user"], r["frame"]
        at = round(r["arrival_ms"] - (30 * PERIOD if hot else 0), 6)
        owner = homes[user] if hot and at < 0 else -1
        rows.append(
            (
                user,
                frame,
                index[names[user]],
                frame % 180,
                r["epoch"],
                at,
                round(at + PERIOD / budget, 6),
                owner,
            )
        )
    if hot:
        device = (seed - 4101) % 4
        for n, (at, _, duration) in enumerate(background_jobs(seed, *BURSTS[scenario])):
            rows.append(
                (-1, n, index["s1d180v213"], background_frame, 0, at, round(at + duration, 6), device)
            )
    return sorted(rows, key=lambda row: (row[5], row[0]))


def write_plan(tmp: Path, args, traces, calibration):
    costs, background_frame, background_ms = calibration
    with (tmp / "costs.txt").open("x") as f:
        for row in costs:
            print(*row, file=f)
        print(background_ms, file=f)
    with (tmp / "plan.txt").open("x") as plan:
        print(args.users, file=plan)
        for scenario in args.cases:
            name = f"{scenario}_{args.users}_{args.seed}_{args.budget}"
            jobs = schedule(traces, args.users, args.seed, scenario, args.budget, background_frame)
            with (tmp / (name + ".txt")).open("x") as f:
                for row in jobs:
                    print(*row, file=f)
            policies = list(args.policies or (HOT if scenario in BURSTS else COLD))
            if scenario in BURSTS and not set(policies) <= {*HOT, "guarded"}:
                raise ValueError("已热干预需要相同的候选表预热")
            Random(f"{args.seed}-{scenario}-{args.users}-{args.budget}").shuffle(policies)
            for policy in policies:
                print(name, policy, file=plan)
