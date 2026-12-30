"""把第三章 E2 相机输入组织为多用户开环请求，检查时序与指标口径。

此处以单卡开发端常数同时充当预测和服务时间，仅用于 CPU 联调。
回放器只向策略传入当前代次、当前设备预计成本和剩余时限。
"""
import argparse
import csv
import gzip
import hashlib
import heapq
import json
import math
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from policy import Device, State, choose
from screen import HERE, TABLES

PROJECTION = "ux uy uz rx ry rz nx ny nz ex ey ez".split()
CONTROL = ["d", "h1", "h2", "h3"]
POLICIES = ("pin", "move", "greedy", "credit", "rescue", "guarded")
TRACE_SET = {f"s{z}d{length}v{az}": z for z in (1, 4)
             for length in (1, 15, 180) for az in (213, 250)}


def read_inputs(root):
    grouped = defaultdict(list)
    inputs = {}
    for path in sorted(root.glob("E2_*/*.input.csv.gz")):
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                if row["model"] != "REGIS" or row["trace"] not in TRACE_SET:
                    continue
                inputs[path.name] = path
                grouped[row["trace"]].append(row)
    if set(grouped) != set(TRACE_SET):
        raise ValueError("缺少 REGIS 开发轨迹")
    for name, rows in grouped.items():
        last = None
        epoch = 0
        if [int(r["frame"]) for r in rows] != list(range(180)):
            raise ValueError(f"{name} 帧号不连续")
        for r in rows:
            signature = tuple(r[k] for k in PROJECTION)
            if r["event"] == "start":
                epoch += 1
            elif signature != last:
                raise ValueError(f"{name} 段内投影变化，需重新核验状态键")
            r["epoch"] = epoch
            last = signature
    return grouped, {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sorted(inputs.items())}


def requests(grouped, users, synchronized, seed, fps, all_new=False, spread=False):
    candidates = sorted(k for k, rows in grouped.items() if (rows[-1]["epoch"] == 180) == all_new)
    if users % len(candidates):
        raise ValueError("联调按候选轨迹等量复用")
    randomizer = random.Random(seed)
    names = candidates * (users // len(candidates))
    randomizer.shuffle(names)
    period = 1000 / fps
    jobs = []
    for user, name in enumerate(names):
        phase = 0.0 if synchronized else period * randomizer.random()
        # 在 [-179,0] 个帧周期内预先启动，从第一个完整视图开始执行。
        shift = random.Random(seed * 10000 + user).randrange(180) if spread else 0
        sequence = grouped[name]
        for frame in range(180 + shift):
            row = sequence[frame % 180]
            epoch = row["epoch"] + (frame // 180) * sequence[-1]["epoch"]
            arrival = round(phase + (frame-shift) * period, 6)
            jobs.append(dict(user=user, frame=frame, arrival_ms=arrival, deadline_ms=round(arrival+period, 6),
                             model="REGIS", zoom=TRACE_SET[name], epoch=epoch,
                             **{k: row[k] for k in PROJECTION + CONTROL}))
    return sorted(jobs, key=lambda x: (x["arrival_ms"], x["user"])), names


def replay(jobs, costs, cards, policy, actual=None, *, background=(), pin_preroll=False):
    """每个会话仅允许一个请求在设备队列或执行中。释放事件独立于完成事件。"""
    admission, strategy = "immediate", policy
    for mode in ("delay", "bounded", "recover", "direct"):
        if policy.startswith(mode + "_"):
            admission, strategy = mode, policy.removeprefix(mode + "_")
            break
    if policy == "light":
        strategy = "pin"
    events = [(r["arrival_ms"], 2, i, None) for i, r in enumerate(jobs)]
    for number, (at, g, ms) in enumerate(background, 1):
        if not (0 <= g < cards and at >= jobs[0]["arrival_ms"] and ms > 0):
            raise ValueError("外部作业的时刻、设备或耗时无效")
        events.append((at, 1, -number, (g, ms)))
    heapq.heapify(events)
    waiting = defaultdict(deque)
    states = defaultdict(lambda: State(0, None))
    busy = set()
    free = [jobs[0]["arrival_ms"]] * cards  # 仅用来安排仿真完成事件
    predicted = [deque() for _ in range(cards)]
    running_since = free.copy()
    service = [0.0] * cards
    actions = Counter()
    response = []
    per_user = defaultdict(list)
    late = initial_late = initial = 0
    switches = 0
    previous_device = {}
    while events:
        now, kind, i, completion = heapq.heappop(events)
        if i < 0:
            # 背景作业按到达顺序占用同一队列。仅从到达时起让调度器看到它。
            g, duration = completion
            if kind == 1:
                if not predicted[g]:
                    running_since[g] = now
                predicted[g].append(duration)
                free[g] = max(now, free[g]) + duration
                heapq.heappush(events, (free[g], 0, i, completion))
            else:
                predicted[g].popleft()
                running_since[g] = now
            continue
        job = jobs[i]
        user = job["user"]
        if kind == 0:
            new_state, g, was_initial = completion
            predicted[g].popleft()
            running_since[g] = now
            busy.remove(user)
            states[user] = new_state
            if job["arrival_ms"] >= 0:
                response.append(now - job["arrival_ms"])
                late += int(now > job["deadline_ms"])
                initial += int(was_initial)
                initial_late += int(was_initial and now > job["deadline_ms"])
                per_user[user].append(now <= job["deadline_ms"])
        else:
            waiting[user].append(i)
        if user in busy or not waiting[user]:
            continue
        i = waiting[user].popleft()
        job = jobs[i]
        cost = costs[str(job["zoom"])]
        if policy == "light":
            cost = dict(cost, B=cost["light_B"], U=cost["light_U"])
        devices = []
        for g, queue in enumerate(predicted):
            elapsed = now - running_since[g]
            remaining = sum(queue) - min(elapsed, queue[0]) if queue else 0
            devices.append(Device(g, remaining, cost["U"], cost["V"], cost["B"]))
        old = states[user]
        was_initial = job["epoch"] != old.epoch
        rule = "pin" if pin_preroll and job["arrival_ms"] < 0 else strategy
        d = choose(old, job["epoch"], devices, job["deadline_ms"] - now, rule, admission=admission)
        a = d.action
        label = a.mode
        if was_initial or old.owner is None:
            if a.mode == "redraw":
                label = "cold_redraw"
            elif a.mode == "build":
                label = "initial" if was_initial else "deferred_build"
            else:
                raise AssertionError("无表时误用复用或复制")
        estimate = {"reuse": cost["U"], "redraw": cost["V"], "build": cost["B"]}[a.mode]
        if not predicted[a.gpu]:
            running_since[a.gpu] = now
        predicted[a.gpu].append(estimate)
        # 只有在动作已定之后，事件引擎才访问隔离运行的耗时样本。
        duration = actual(job, policy, label, estimate) if actual else estimate
        start = max(now, free[a.gpu])
        free[a.gpu] = start + duration
        if not actual and not math.isclose(free[a.gpu], now + a.finish, abs_tol=1e-8):
            raise AssertionError("执行与预测时间口径不一致")
        if job["arrival_ms"] >= 0:
            service[a.gpu] += duration
            switches += int(previous_device.get(user, a.gpu) != a.gpu)
            actions[label] += 1
        previous_device[user] = a.gpu
        busy.add(user)
        heapq.heappush(events, (free[a.gpu], 0, i, (d.next_state, a.gpu, was_initial)))
    measured = sum(r["arrival_ms"] >= 0 for r in jobs)
    if busy or any(predicted) or any(waiting.values()) or len(response) != measured or sum(actions.values()) != measured:
        raise AssertionError("请求未守恒")
    response.sort()
    worst = min(sum(x) / len(x) for x in per_user.values())
    return dict(policy=policy, arrivals=measured, late=late, late_pct=round(100*late / measured, 4),
                mean_ms=round(math.fsum(response)/measured, 6),
                p95_ms=round(response[math.ceil(0.95 * len(response))-1], 6),
                worst_user_ontime_pct=round(100*worst, 4), initial=initial, initial_late=initial_late,
                first_builds=actions["initial"], cold_redraws=actions["cold_redraw"],
                deferred_builds=actions["deferred_build"],
                same_view_moves=actions["build"], redraws=actions["redraw"], reuses=actions["reuse"],
                card_changes=switches, gpu_ms=round(sum(service), 6), end_ms=round(max(free), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=TABLES.parents[1] / "validation" / "E2")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--export", type=Path, help="可选，导出 8 会话错峰请求 CSV 至指定文件")
    args = parser.parse_args()
    grouped, hashes = read_inputs(args.e2)
    costs = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))["development_ms"]
    rows = []
    for users, sync, all_new in ((8, False, False), (32, False, False), (32, True, False),
                                 (64, False, False), (8, False, True)):
        jobs, _ = requests(grouped, users, sync, 4101, 60, all_new)
        digest = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
        if args.export and users == 8 and not all_new:
            with args.export.open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=jobs[0].keys())
                writer.writeheader()
                writer.writerows(jobs)
        for cards in (2, 4):
            for policy in POLICIES:
                scores = replay(jobs, costs, cards, policy)
                if all_new and scores["initial"] != len(jobs):
                    raise AssertionError("全换视图时命中了旧状态")
                rows.append(dict(cards=cards, users=users, sync=int(sync), all_new=int(all_new),
                                 seed=4101, fps=60, **scores, request_sha256=digest))
    with (args.results / "rehearsal.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.results / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(f"{len(grouped)} 条开发轨迹，{len(rows)} 组 CPU 联调，{sum(r['arrivals'] for r in rows)} 次请求终结")


if __name__ == "__main__":
    main()
