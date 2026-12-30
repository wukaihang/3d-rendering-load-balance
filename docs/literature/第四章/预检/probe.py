"""CPU 机制校验。受控外部等待样例用于构造反例，不模拟真实多用户排队分布。"""
import argparse
import csv
import json
import math
from dataclasses import replace
from itertools import product
from pathlib import Path

from policy import Device, State, choose
from screen import HERE, minimum_frames


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def check_transitions():
    owner = Device(0, 3, 0.2, 1, 5)
    helper = Device(1, 0, 0.2, 1, 5)
    state = State(1, 0)
    saved = choose(state, 1, [owner, helper], 10)
    require(saved.action.mode == "redraw" and saved.next_state.owner == 0, "代绘改变了归属")
    require(saved.next_state.credit > 0, "连续压力未入账")
    idle = replace(owner, wait=0)
    resume = choose(saved.next_state, 1, [idle, helper], 10)
    require(resume.action.mode == "reuse" and resume.next_state == state, "回归热卡未清账")
    cut = choose(saved.next_state, 2, [idle, helper], 10)
    require(cut.action.mode == "build" and cut.next_state == State(2, 0), "新视图误读旧表")
    blocked = replace(helper, room=False, copy_extra=0.1)
    direct = choose(saved.next_state, 1, [owner, blocked], 10)
    require(direct.action.mode == "redraw" and direct.next_state == state, "容量约束失效")
    no_table = choose(state, 2, [replace(owner, room=False), blocked], 10)
    require(no_table.next_state.owner is None and no_table.action.mode == "redraw", "无表回退失效")
    cold = choose(saved.next_state, 2, [owner, helper], 4, admission="delay")
    require(cold.next_state == State(2, None) and cold.action.mode == "redraw", "延后时未清除旧表")
    again = choose(cold.next_state, 2, [owner, helper], -1, admission="delay")
    require(again == cold, "超时且无表时应继续直接绘制")
    ready = choose(cold.next_state, 2, [owner, helper], 5, admission="delay")
    require(ready.next_state == State(2, 1) and ready.action.mode == "build", "未补建可按时完成的表")
    stay = choose(state, 1, [owner, replace(helper, copy_extra=0.1)], 10, "stay")
    require(stay.action.mode == "redraw" and stay.next_state == state, "禁止迁移时更改了归属")
    recover = choose(cold.next_state, 2, [owner, helper], 0, admission="recover")
    require(recover.action.mode == "build", "全部迟到时应能恢复建表")
    nxt = State(2, None)
    for step in range(1, 7):
        x = choose(nxt, 2, [owner, helper], 1, admission="bounded")
        require(x.action.mode == ("build" if step == 6 else "redraw"), "延后成本累计错误")
        nxt = x.next_state
    reset = choose(State(1, None, None, 10), 2, [owner, helper], 1, admission="bounded")
    require(reset.next_state == State(2, None, None, 0.8), "新视图继承了延后成本")
    one = choose(state, 1, [owner, helper], 10, "fixed2")
    two = choose(one.next_state, 1, [owner, helper], 10, "fixed2")
    require(one.next_state.credit == 1 and two.next_state == State(1, 1), "固定帧数触发错误")
    copied = choose(state, 1, [owner, replace(helper, copy_extra=0.3)], 10)
    require(copied.action.mode == "copy" and copied.next_state.owner == 1, "可行复制未命中")
    cheap = replace(helper, build=0.7, copy_extra=1)
    require(choose(state, 1, [owner, cheap], 10).action.mode == "build", "未选较快重建")
    almost = State(1, 0, 1, 4.7)
    guarded = choose(almost, 1, [owner, helper], 1)
    require(guarded.deadline_guard and guarded.action.mode == "redraw", "按期帧被主动挤出")
    moved = choose(almost, 1, [owner, helper], 5)
    require(moved.action.mode == "build" and moved.next_state == State(1, 1), "未在时限端点迁移")
    other = choose(almost, 1, [owner, replace(helper, wait=1), replace(helper, gpu=2)], 10)
    require(other.next_state == State(1, 0, 2, 0.8), "新目标继承了旧目标的累计量")
    require(minimum_frames(5, 2, 1) is None and minimum_frames(1, 1, 1) == 1, "退化交点错误")
    require(minimum_frames(5, 1, 2) == 4, "整数交点错误")
    try:
        choose(state, 0, [owner], 10)
    except ValueError:
        pass
    else:
        raise AssertionError("接受过期代次")


def check_rent_or_buy():
    # 目标卡热执行为 1，建表 6，迁移增量 K=5。等待量构成非负的逐帧增量 x。
    trials = 0
    helper = Device(1, 0, 1, 10, 6)
    for count in range(1, 7):
        for increments in product((0.5, 1, 2, 4, 7), repeat=count):
            state = State(1, 0)
            overhead = 0
            for wait in increments:
                home = Device(0, wait, 1, 10, 6)
                result = choose(state, 1, [home, helper], 99)
                state = result.next_state
                overhead += result.action.finish - 1
            oracle = min([sum(increments)] + [sum(increments[:i]) + 5 for i in range(count)])
            require(oracle <= overhead < 2 * oracle, (increments, oracle, overhead))
            trials += 1
    return trials


def check_screen(results):
    with (results / "conditions.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    require(len(rows) == 60, "输入需要 60 条非单帧驻留轨迹")
    for row in rows:
        b, u, v = (float(row[k]) for k in ("B_ms", "U_ms", "V_ms"))
        k = int(row["crossover_frames"])
        first = next(n for n in range(1, 181) if b + (n-1)*u <= n*v)
        delayed = next(n for n in range(k, 181) if (k-1)*v + b + (n-k)*u <= n*v)
        require(first == k and delayed == int(row["delayed_move_break_even_frames"]), row["trace"])
    return len(rows)


def run_probe(cost, name, waits, slack, policy):
    b, u, v = (cost[x] for x in ("B", "U", "V"))
    state = State(0, 0)
    modes, times = [], []
    guards = 0
    for wait in waits:
        devices = [Device(0, wait, u, v, b), Device(1, 0, u, v, b)]
        d = choose(state, 0, devices, slack, policy)
        modes.append(d.action.mode)
        times.append(d.action.finish)
        guards += int(d.deadline_guard)
        state = d.next_state
    return dict(case=name, policy=policy, frames=len(waits), slack_ms=slack,
                sum_predicted_ms=round(math.fsum(times), 6), redraws=modes.count("redraw"),
                builds=modes.count("build"), guards=guards, missed=sum(t > slack for t in times),
                actions=" ".join(modes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    results = parser.parse_args().results
    check_transitions()
    trials = check_rent_or_buy()
    count = check_screen(results)
    costs = json.loads((results / "summary.json").read_text(encoding="utf-8"))["development_ms"]
    rows = []
    for zoom, cost in costs.items():
        k = minimum_frames(cost["B"], cost["U"], cost["V"])
        cases = [
            ("idle", [0]*24, 10),
            ("short", [3]*2 + [0]*22, 10),
            ("boundary", [3]*k + [0]*(24-k), 10),
            ("long", [3]*24, 10),
            ("deadline", [3]*24, 2),
            ("severe", [8]*24, 10),
        ]
        for name, waits, slack in cases:
            for policy in ("pin", "move", "greedy", "credit"):
                row = run_probe(cost, name, waits, slack, policy)
                rows.append(dict(zoom=zoom, **row))
    with (results / "probes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"状态转移检查通过，{trials} 条有限序列，{count} 组临界点，{len(rows)} 个受控算例")


if __name__ == "__main__":
    main()
