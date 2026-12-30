"""核对输入摘要、策略配对、请求守恒。--rerun 在临时目录重跑并比较输出。"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from policy import FIXED
from probe import check_screen, check_transitions, require
from rehearse import POLICIES
from screen import HERE, TABLES
from sensitivity import BASE, VARIANTS

FILES = ("conditions.csv", "summary.json", "probes.csv", "rehearsal.csv", "inputs.json",
         "sensitivity.csv", "timings.json", "pressure.csv")
ACTIONS = ("first_builds", "cold_redraws", "deferred_builds", "redraws", "same_view_moves", "reuses")
SAMPLE = (("rehearsal", 60, 311040, POLICIES), ("sensitivity", 920, 7286400, VARIANTS),
          ("pressure", 1760, 8448000, (*BASE, *FIXED)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(output, tables, e2):
    def manifest(name):
        return json.loads((output / name).read_text(encoding="utf-8"))
    locked = manifest("summary.json")["sha256"]
    sources = {tables / name: value for name, value in locked.items()}
    for group in ("inputs.json", "timings.json"):
        for name, value in manifest(group).items():
            paths = list(e2.glob("E2_*/" + name))
            require(len(paths) == 1, f"缺少文件或文件名重复 {name}")
            sources[paths[0]] = value
    require(len(sources) == 16, "源表、轨迹、计时文件数量异常")
    for path, expected in sources.items():
        require(digest(path) == expected, f"输入摘要发生变化 {path}")
    print("16 份输入的 SHA-256 匹配")


def verify_rows(output, name, count, arrivals, policies):
    with (output / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    require(len(rows) == count and sum(int(r["arrivals"]) for r in rows) == arrivals, name)
    paired = defaultdict(set)
    alternatives = defaultdict(set)
    for r in rows:
        key = tuple(r.get(k, "") for k in ("cards", "users", "phase", "sync", "all_new", "seed",
                                           "fps", "case", "budget_ms"))
        paired[key].add((r["request_sha256"], r.get("pressure_sha256"), r["initial"]))
        scale = float(r.get("build_scale", 1))
        variant = (r["policy"], scale)
        require(variant not in alternatives[key], f"{name} 重复策略 {key} {variant}")
        alternatives[key].add(variant)
        n = int(r["arrivals"])
        require(sum(int(r[k]) for k in ACTIONS) == n, f"{name} 动作计数 {key}")
        require(0 <= int(r["initial_late"]) <= min(int(r["late"]), int(r["initial"])) <= n, key)
        require(round(100 * int(r["late"]) / n, 4) == float(r["late_pct"]), key)
        require(n == int(r["users"]) * (150 if name == "pressure" else 180), key)
        if r["policy"].endswith(("pin", "stay", "light")):
            require(int(r["same_view_moves"]) == 0, f"{name} 固定状态迁移 {key}")
        if r.get("all_new") == "1":
            require(int(r["initial"]) == n and int(r["reuses"]) == 0, key)
        if name == "pressure":
            require(int(r["initial"]) + int(r["cold_redraws"]) + int(r["deferred_builds"]) == 0, key)
    for key, seen in alternatives.items():
        expected = {(policy, 1.0) for policy in policies}
        changed = ()
        if name == "sensitivity" and key[2] == "aligned":
            changed = ("delay_pin", "bounded_pin", "recover_pin")
        if name == "pressure" and key[7] in ("sustained", "heavy", "irregular"):
            changed = ("credit", "move", "fixed4")
        expected.update((policy, scale) for policy in changed for scale in (0.75, 1.25))
        require(seen == expected and len(paired[key]) == 1, f"{name} 对照未配齐或输入不同 {key}")
    print(f"{name} 通过，{len(paired)} 组配对输入，{count} 个策略条件，{arrivals:,} 个计分请求")


def rerun(results, tables, e2):
    with tempfile.TemporaryDirectory(prefix="ch4-replay-") as tmp:
        path = Path(tmp)
        def run(script):
            command = [sys.executable, "-B", str(HERE / (script + ".py"))]
            if script == "screen":
                command += ["--tables", str(tables), "--out", tmp]
            else:
                command += ["--results", tmp]
                if script != "probe":
                    command += ["--e2", str(e2)]
            subprocess.run(command, check=True)
        run("screen")
        run("probe")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, ("rehearse", "sensitivity", "pressure")))
        for name in FILES:
            require(digest(path / name) == digest(results / name), f"重跑结果不同 {name}")
        print(f"重跑成功，{len(FILES)} 份输出与存档逐字节相同")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--e2", type=Path, default=TABLES.parents[1] / "validation" / "E2")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    verify_inputs(args.results, args.tables, args.e2)
    check_transitions()
    check_screen(args.results)
    for group in SAMPLE:
        verify_rows(args.results, *group)
    if args.rerun:
        rerun(args.results, args.tables, args.e2)


if __name__ == "__main__":
    main()
