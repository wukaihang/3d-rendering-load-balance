"""对已建立的表注入外部排队压力。所有策略共享预热和背景到达，压力独立于策略。"""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

from policy import FIXED
from rehearse import read_inputs, replay, requests
from screen import HERE, TABLES
from sensitivity import BASE, durations, samples

PERIOD = 1000 / 60
USERS = 32
CASES = (
    ("idle", 0, 0, False),
    ("brief", 2, 3, False),
    ("medium", 24, 3, False),
    ("sustained", 120, 3, False),
    ("shuffled", 120, 3, True),
    ("heavy", 120, 12, False),
    ("irregular", 120, 12, True),
)


def background_jobs(seed, count, duration, irregular):
    rng = random.Random(100_000 + seed)
    return [(round((i + (rng.random() if irregular else 0)) * PERIOD, 6), 0, duration)
            for i in range(count)]


def check_fifo(costs):
    job = dict(user=0, arrival_ms=0, deadline_ms=10, zoom=1, epoch=1)
    build = costs["1"]["B"]
    for on, expected in ((0, build + 3), (1, build), (20, build)):
        r = replay([job], costs, 1, "pin", background=[(on, 0, 3)])
        if not math.isclose(r["mean_ms"], expected, abs_tol=1e-6):
            raise AssertionError("背景作业插队或被提前看到")
    # 只有背景到达后，才能改变设备选择。后台作业计时不进入用户成本。
    r = replay([job], costs, 2, "pin", background=[(0, 0, 3)])
    if not math.isclose(r["mean_ms"], build, abs_tol=1e-6):
        raise AssertionError("两卡任务应分派到空闲卡")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=TABLES.parents[1] / "validation" / "E2")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    grouped, _ = read_inputs(args.e2)
    times, _ = durations(args.e2, grouped)
    long_views = {k: v for k, v in grouped.items() if v[-1]["epoch"] == 1}
    if len(long_views) != 4:
        raise AssertionError("需要四条固定视图输入")
    costs = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))["development_ms"]
    check_fifo(costs)
    rows = []
    for seed in range(4101, 4106):
        original, names = requests(long_views, USERS, False, seed, 60)
        for budget in (PERIOD, PERIOD / 2):
            jobs = []
            for job in original:
                at = round(job["arrival_ms"] - 30 * PERIOD, 6)
                jobs.append(dict(job, arrival_ms=at, deadline_ms=round(at + budget, 6)))
            request_hash = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
            for case, count, duration, irregular in CASES:
                bg = background_jobs(seed, count, duration, irregular)
                digest = hashlib.sha256(json.dumps(bg).encode()).hexdigest()
                for cards in (2, 4):
                    for policy in (*BASE, *FIXED):
                        scales = [1.0]
                        if case in ("sustained", "heavy", "irregular") and policy in ("credit", "move", "fixed4"):
                            scales += [0.75, 1.25]
                        for scale in scales:
                            result = replay(jobs, costs, cards, policy, actual=samples(names, times, scale),
                                            background=bg, pin_preroll=True)
                            if result["arrivals"] != 150 * USERS or result["initial"] or result["cold_redraws"]:
                                raise AssertionError("计分段混入预热或无表任务")
                            if policy in ("pin", "stay") and result["same_view_moves"]:
                                raise AssertionError("固定归属对照出现迁移")
                            rows.append(dict(cards=cards, users=USERS, case=case, seed=seed, fps=60,
                                             budget_ms=round(budget, 6), bursts=count, burst_ms=duration,
                                             build_scale=scale, **result, request_sha256=request_hash,
                                             pressure_sha256=digest))
    with (args.results / "pressure.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} 组外部负载对照，计分请求 {sum(r['arrivals'] for r in rows)} 次")


if __name__ == "__main__":
    main()
