"""以历史隔离单卡逐帧时序替代固定服务时间，比较同时启动和预先错开视图。"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from rehearse import POLICIES, read_inputs, replay, requests
from screen import HERE, TABLES, finite_positive

BASE = (*POLICIES, "stay")
VARIANTS = (*BASE, "light", "direct_pin", *("delay_" + policy for policy in BASE),
            "bounded_pin", "recover_pin", "bounded_guarded", "recover_guarded")


def durations(root, grouped):
    data = defaultdict(dict)
    hashes = {}
    for path in sorted(root.glob("E2_*/*.frames.csv.gz")):
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as src:
            for r in csv.DictReader(src):
                if r["model"] != "REGIS" or r["trace"] not in grouped or r["cards"] != "1":
                    continue
                method = r["method"]
                if method not in ("sortedH", "V", "finalC"):
                    continue
                name, index, repeat = r["trace"], int(r["frame"]), int(r["round"])
                if r["event"] != grouped[name][index]["event"]:
                    raise ValueError(f"{path.name} 事件与相机输入不匹配")
                if int(r["global_key"]) or int(r["color"]):
                    raise ValueError(f"{path.name} 存在键或颜色差异")
                if method == "sortedH" and int(r["build"]) != int(r["event"] == "start"):
                    raise ValueError(f"{path.name} 状态建立与视图边界不一致")
                key = name, index, method
                if repeat in data[key]:
                    raise ValueError(f"{key} 轮次重复")
                data[key][repeat] = finite_positive(r["ms"])
                hashes[path.name] = path
    if len(data) != len(grouped)*180*3 or any(set(x) != set(range(1,25)) for x in data.values()):
        raise ValueError("轨迹、方法、帧或 24 轮未覆盖")
    return ({k: median(v.values()) for k, v in data.items()},
            {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sorted(hashes.items())})


def samples(names, times, build_scale=1.0):
    """同帧实际样本只在动作确定后读取，未观测到的同视图建表单独设置倍率。"""
    def measured(job, policy, action, estimate):
        if action in ("build", "deferred_build"):
            return estimate * build_scale
        if policy == "light":
            method = "finalC"
        else:
            method = "V" if action in ("redraw", "cold_redraw") else "sortedH"
        return times[names[job["user"]], job["frame"] % 180, method]
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2", type=Path, default=TABLES.parents[1] / "validation" / "E2")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    grouped, _ = read_inputs(args.e2)
    times, hashes = durations(args.e2, grouped)
    costs = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))["development_ms"]
    rows = []
    for users, cards in ((32, 2), (32, 4), (64, 4), (48, 2)):
        for phase in ("aligned", "spread"):
            for seed in range(4101, 4106):
                jobs, names = requests(grouped, users, False, seed, 60, spread=phase == "spread")
                digest = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()

                for policy in VARIANTS:
                    scales = [1.0]
                    if phase == "aligned" and policy in ("delay_pin", "bounded_pin", "recover_pin"):
                        scales += [0.75, 1.25]
                    for scale in scales:
                        measured = samples(names, times, scale)
                        scores = replay(jobs, costs, cards, policy, actual=measured)
                        if scores["arrivals"] != users * 180:
                            raise AssertionError("预滚动帧与计分帧混淆")
                        rows.append(dict(cards=cards, users=users, phase=phase, seed=seed, fps=60,
                                         build_scale=scale, **scores, request_sha256=digest))
    with (args.results / "sensitivity.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.results / "timings.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(f"核对 {len(times)*24} 条历史单卡计时记录，{len(rows)} 组敏感性检查")


if __name__ == "__main__":
    main()
