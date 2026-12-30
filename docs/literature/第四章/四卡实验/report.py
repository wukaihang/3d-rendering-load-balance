"""核对四卡标定与逐请求日志，按会话、日程和配对动作出表。"""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from run import HERE, MODELS, completed, costs_from_samples, inputs, load, require, sha, write_plan
from design import BURSTS

LINKS = {(src, dst) for src in range(4) for dst in range(4) if src != dst}
TRACES = {f"s{z}d180v{angle}" for z in (1, 4) for angle in (213, 250)}


def verify_block(path):
    identity = load(path / "complete.json")["identity"]
    require(completed(path, identity), f"不完整的批次 {path}")
    return identity


def verify_hardware(hw):
    require(len(hw) == 12 and set(zip(hw.src, hw.dst)) == LINKS, "需要 12 个有向设备对")
    require(hw.pci_bus.nunique() == 4 and hw.groupby("src").pci_bus.nunique().eq(1).all(), "设备重复或换序")
    require((hw.free_before > hw.free_workspace).all() and (hw.free_workspace > hw.free_slots).all(),
            "显存计量异常")


def verify_audit(df):
    require((df[["key_diff", "color_diff"]] == 0).all().all(), "逐像素审计失败")
    ties = df[df.path == "tie"]
    require(len(ties) == 4 and set(ties.src) == set(range(4)) and ties.frames.eq(7).all(), "同深度检查不全")
    real = df[df.trace != "synthetic"]
    require(set(real.trace) == TRACES and len(real) == 320, "强制路径轨迹不全")
    for _, x in real.groupby("trace"):
        local = x[x.path == "local"]
        require(set(local.src) == set(range(4)) and local.detected_stale.eq(1).all()
                and local.threshold_checks.gt(0).all() and local.frames.eq(22).all(), "漏检负对照")
        for (src, dst), d in x.groupby(["src", "dst"]):
            if src == dst:
                require(set(d.path) == {"local", "rotate-H"} and d.frames.sum() == 29, "轮换返回检查")
            else:
                gaps = d[d.path == "D-H"]
                require(set(gaps.gap) == {1, 2, 4, 8, 16} and gaps.frames.eq(gaps.gap + 2).all(), "代绘长度")
                require(d[d.path == "D-R-H-cancel-H-C-H"].frames.tolist() == [6], "接管与中断检查")
        require(set(zip(x.src, x.dst)) == LINKS | {(i, i) for i in range(4)}, "设备对覆盖不全")
    return real


def verify_samples(data, delivery):
    require(len(data) == 10560 and set(data.trace) == TRACES and set(data["round"]) == set(range(30)),
            "动作标定数量异常")
    nonnegative = ["ms", "gpu_ms", "fill_ms", "sort_ms", "lower_ms", "query_ms", "color_ms", "d2h_ms", "h2d_ms"]
    require(np.isfinite(data[nonnegative]).all().all() and data[nonnegative].ge(0).all().all()
            and data.ms.gt(0).all(), "非法计时")
    require(data.frame.eq(48 + 4 * data["round"]).all(), "配对帧号变化")
    require(data.wire_bytes.eq(data.table_bytes * 2 * data.action.eq("C")).all(), "传输字节异常")
    local = data[data.condition == "local"]
    require(set(local.action) == {"B", "B1", "B4", "B8", "L0", "L1", "V", "H", "D", "return"}
            and len(local) == 4800 and not local.duplicated(["trace", "round", "dst", "action"]).any(),
            "设备动作覆盖不全")
    link = data[data.condition != "local"]
    require(set(link.condition) == {"isolated", "ring"} and set(zip(link.src, link.dst)) == LINKS, "复制覆盖")
    grouped = ["trace", "zoom", "condition", "src", "dst"]
    pairs = link.pivot(index=grouped + ["round"], columns="action", values=["ms", "table_bytes", "order"])
    require(len(pairs) == 2880 and not pairs.isna().any().any()
            and pairs.table_bytes.C.eq(pairs.table_bytes.R).all() and pairs.order.C.ne(pairs.order.R).all(),
            "重建和复制的输入未配齐")
    d = pairs.ms.copy()
    d["diff_ms"] = d.C - d.R
    d["copy_wins"] = d.C < d.R
    d["table_bytes"] = pairs.table_bytes.C
    summary = d.groupby(level=grouped).agg(C_ms=("C", "median"), R_ms=("R", "median"),
            delta_ms=("diff_ms", "median"), copy_wins=("copy_wins", "sum"),
            pairs=("diff_ms", "size"), table_bytes=("table_bytes", "first")).reset_index()
    require(len(summary) == 96 and summary.pairs.eq(30).all(), "设备对轮次不全")
    require(len(delivery) == 960 and not delivery.duplicated(["trace", "round", "gpu", "action"]).any()
            and delivery.wire_bytes.eq((delivery.gpu != 0) * 2 * 1920 * 1080 * 12).all()
            and (delivery[["key_diff", "color_diff"]] == 0).all().all(), "固定出口回传或像素异常")
    return summary


def calibrations(root, tables):
    manifest = {}
    for model in MODELS:
        path = root / "calibrate" / model
        if not path.exists():
            continue
        meta = verify_block(path)
        require(meta["mode"] == "calibrate" and meta["model"] == model, "标定模型")
        hw, audit, data, delivery = [pd.read_csv(path / (file + ".csv"))
                                     for file in ("hardware", "audit", "samples", "delivery")]
        verify_hardware(hw)
        verify_audit(audit)
        pairs = verify_samples(data, delivery)
        for key, df in (("hardware", hw), ("audit", audit), ("links", pairs), ("samples", data),
                        ("delivery", delivery)):
            tables[key].append(df.assign(model=model))
        manifest[model] = {"geometry": meta["geometry"], "calibration": sha(path / "complete.json"),
                           "traces": sha(path / "traces.txt"), "binary": meta["binary"]}
    require(manifest, "缺少四卡标定")
    return manifest

def quantile(values, p):
    # Nearest rank, including tied values.
    return np.sort(values)[math.ceil(len(values) * p) - 1]


def verify_choices(df, policy, costs):
    """Feed logged queue estimates to the original pure function, never the measured durations."""
    from policy import Device, State, choose

    if policy in ("history", "round", "mapped", "shortest", "light"):
        return
    admission, _, rule = policy.rpartition("_")
    states = {}
    for r in df.itertuples(index=False):
        if r.warm >= 0:
            states[r.user] = State(r.epoch, r.warm)
            continue
        state = states.get(r.user, State(0, None))
        hot, direct, build, delay, rebuild, *_ = costs[int(r.zoom == 4)]
        b = build if r.initial else (rebuild if r.before >= 0 else delay)
        devices = [Device(i, q, hot, direct, b, r.rooms[i] == "1") for i, q in enumerate((r.q0, r.q1, r.q2, r.q3))]
        d = choose(state, r.epoch, devices, r.deadline - r.dispatch, rule, admission=admission or "immediate")
        mode = {"B": "build", "A": "build", "R": "build", "D": "redraw", "V": "redraw", "H": "reuse"}[r.action]
        require((mode, r.gpu, bool(r.guard)) == (d.action.mode, d.action.gpu, d.deadline_guard)
                and abs(r.credit - d.next_state.credit) < 1e-6,
                f"策略偏离预检 {policy} user={r.user} frame={r.frame}")
        states[r.user] = d.next_state


def summarize(path, name, policy, costs, check_policy):
    case, users, seed, budget = name.split("_")
    users, seed, budget = int(users), int(seed), int(budget)
    schedule = path / (name + ".txt")
    log = path / (name + "-" + policy + ".csv")
    plan = pd.read_csv(schedule, sep=" ", names="user frame trace source_frame epoch arrival deadline warm".split())
    df = pd.read_csv(log, dtype={"rooms": str})
    for key in ("user", "frame", "epoch", "arrival", "deadline"):
        require(np.array_equal(df[key], plan[key]), f"日程不一致 {log} {key}")
    df["warm"] = plan.warm
    require(df.gpu.isin(range(4)).all() and df.rooms.str.fullmatch("[01]{4}").all(), "设备字段")
    clock = df[["arrival", "dispatch", "queued", "start", "finish", "commit"]].to_numpy()
    require(np.isfinite(clock).all() and (np.diff(clock, axis=1) >= 0).all() and df.gpu_ms.gt(0).all(),
            f"计时异常 {log}")
    ordered = df.sort_values("queued", kind="stable")
    require((ordered.start >= ordered.groupby("gpu").finish.shift().fillna(-np.inf)).all(), "设备执行交叠或破坏 FIFO")
    bg = df[df.user < 0]
    require(len(bg) == BURSTS.get(case, (0,))[0] and bg.action.eq("X").all()
            and bg.gpu.eq(bg.warm).all(), "背景任务缺失或迁移")
    requests = df[df.user >= 0].copy()
    require(requests[["key_diff", "color_diff"]].eq(0).all().all(), "在线审计异常")
    require(set(requests.gpu) == set(range(4)) and requests.user.nunique() == users
            and np.array_equal(np.sort(requests.version), np.arange(len(requests)) + 1), "设备或发布序号缺失")
    prior = requests.groupby("user")
    start = requests.epoch.ne(prior.epoch.shift())
    require(requests.initial.eq(start).all() and prior.cumcount().eq(requests.frame).all()
            and requests.dispatch.ge(prior.commit.shift().fillna(-np.inf)).all(), "跨会话乱序或代次错误")
    owner = prior.after.shift().mask(start, -1)
    require(requests.before.eq(owner).all(), "归属未正确交接")
    a = requests.action
    changes = a.isin(["B", "A", "R", "L"])
    require(a.isin(list("HBVADREL")).all() and requests.after.eq(owner.mask(changes, requests.gpu)).all()
            and owner.lt(0).eq(a.isin(list("BAVL"))).all()
            and requests.gpu[a.isin(["E","H"])].eq(owner[a.isin(["E","H"])]).all()
            and requests.gpu[a.isin(["D","R"])].ne(owner[a.isin(["D","R"])]).all()
            and start[a == "B"].all() and not start[a == "A"].any(), "动作与归属冲突")
    require(requests.after.lt(0).eq(requests.table_bytes == 0).all(), "状态字节与归属冲突")
    if check_policy:
        verify_choices(requests, policy, costs)
    x = requests[requests.arrival >= 0].copy()
    per_user = 150 if case in BURSTS else 180
    require(x.groupby("user").size().eq(per_user).all() and len(x) == users * per_user, "计分请求数")
    if case in BURSTS:
        require(x.initial.sum() == 0 and not x.action.isin(["V", "B", "A"]).any()
                and requests[requests.arrival < 0].groupby("user").size().eq(30).all(), "预热污染")
    x["response"] = x.commit - x.arrival
    x["late"] = x.commit > x.deadline
    x["decision"] = (x.queued - x.dispatch) * 1000
    x["queue"] = x.start - x.queued
    x["reset"] = (x.old_target >= 0) & (x.target >= 0) & (x.old_target != x.target)
    x["streak"] = x.groupby("user")["late"].transform(
        lambda v: v.groupby((~v).cumsum()).cumsum())
    series = x.groupby("user").agg(ontime_pct=("late", lambda v: 100 * (1 - v.mean())),
                                   p95_ms=("response", lambda v: quantile(v, .95)),
                                   max_late=("streak", "max"))
    group = dict(case=case, users=users, seed=seed, budget=budget, policy=policy)
    counts = x.action.value_counts()
    activations = np.concatenate([np.ones(len(x)), -np.ones(len(x))])
    moments = np.concatenate([x.start, x.finish])
    concurrency = activations[np.lexsort((activations, moments))].cumsum().max()
    result = dict(**group, arrivals=len(x), late=x.late.sum(), late_pct=100*x.late.mean(),
                  first_late=x.loc[x.initial==1, "late"].sum(), worst_pct=series.ontime_pct.min(),
                  longest=series.max_late.max(), p95_ms=quantile(x.response, .95), p99_ms=quantile(x.response, .99),
                  mean_ms=x.response.mean(), queue_p95_ms=quantile(x.queue, .95),
                  decision_p50_us=quantile(x.decision, .5), decision_p95_us=quantile(x.decision, .95),
                  decision_p99_us=quantile(x.decision, .99), gpu_ms=x.gpu_ms.sum(), service_ms=x.service_ms.sum(),
                  gpu_max_ms=x.groupby("gpu").gpu_ms.sum().max(), peak_concurrent=int(concurrency),
                  held_peak_bytes=x.reserved_bytes.max(), resets=x.reset.sum(), guarded=x.guard.sum(),
                  background_ms=bg.service_ms.median(), drain_ms=max(0.,x.commit.max()-per_user*1000/60),
                  devices=x.gpu.nunique(), audited=len(requests), schedule_hash=sha(schedule), log_hash=sha(log))
    result.update({k: counts.get(k, 0) for k in "BVAHDRLE"})
    result.update({f"gpu{g}": (x.gpu == g).sum() for g in range(4)})
    return result, series.reset_index().assign(**group)


def online_results(root, tables, manifest, check_policy):
    import tempfile
    traces = inputs()
    for model, meta in manifest.items():
        calibration = costs_from_samples(root / "calibrate" / model / "samples.csv")
        for path in sorted((root / "online" / model).glob("u*")):
            job = verify_block(path)
            require(job["calibration"] == meta["calibration"] and job["binary"] == meta["binary"]
                    and job["geometry"] == meta["geometry"] and sha(path / "traces.txt") == meta["traces"]
                    and job["design"] == sha(HERE / "design.py"), "标定、代码或模型不匹配")
            verify_hardware(pd.read_csv(path / "hardware.csv"))
            with tempfile.TemporaryDirectory() as folder:
                temp = Path(folder)
                write_plan(temp, SimpleNamespace(**job), traces, calibration)
                for f in temp.iterdir():
                    require(sha(f) == sha(path / f.name), f"计划复算不一致 {f.name}")
            for order, line in enumerate((path / "plan.txt").read_text().splitlines()[1:]):
                name, policy = line.split()
                row, sessions = summarize(path, name, policy, calibration[0], check_policy)
                tables["scores"].append(pd.DataFrame([dict(row, model=model, order=order)]))
                tables["sessions"].append(sessions.assign(model=model))
            print(f"已核验 {model} {path.name}", flush=True)


def aggregate(tables):
    actions = tables["samples"]
    pairs = []
    for model, df in actions.groupby("model"):
        p = verify_samples(df, tables["delivery"].query("model == @model"))
        pairs.append(p.assign(model=model))
        verify_hardware(tables["hardware"].query("model == @model"))
        verify_audit(tables["audit"].query("model == @model"))
    tables["links"] = pd.concat(pairs, ignore_index=True)
    stats = []
    for (model, zoom), df in actions.groupby(["model", "zoom"]):
        local = df[df.condition == "local"]
        wide = local.pivot(index=["trace", "round", "dst"], columns="action", values="ms")
        out = {k + "_ms": wide[k].median() for k in sorted(wide.columns)}
        remote = tables["delivery"].query("model == @model and zoom == @zoom and gpu != 0")
        out["return_delta_ms"] = (wide["return"] - wide.H).median()
        out["outbound_ms"] = (remote.d2h_ms + remote.h2d_ms).median()
        out["table_MB"] = local[local.action == "B"].table_bytes.median()/1e6
        for cond in ("isolated", "ring"):
            p = df[df.condition == cond].pivot(index=["trace", "round", "src", "dst"],
                                                 columns="action", values="ms")
            out[f"{cond}_R_ms"] = p.R.median()
            out[f"{cond}_C_ms"] = p.C.median()
            out[f"{cond}_C_wins"] = (p.C < p.R).sum()
        out["D_minus_H_ms"] = (wide.D - wide.H).median()
        stats.append(dict(model=model, zoom=zoom, **out))
    tables["actions"] = pd.DataFrame(stats)
    if "scores" not in tables:
        return
    df = tables["scores"]
    users = tables["sessions"]
    keys = ["model", "case", "users", "budget", "policy"]
    group = [*keys, "seed"]
    require(not df.duplicated(group).any() and not users.duplicated([*group,"user"]).any(), "重复计分")
    require(df.groupby(["model","case","users","budget","seed"]).schedule_hash.nunique().eq(1).all(),
            "策略输入不一致")
    require(df.arrivals.eq(df[list("BVAHDRLE")].sum(axis=1)).all()
            and df.arrivals.eq(df[["gpu0", "gpu1", "gpu2", "gpu3"]].sum(axis=1)).all(), "请求未守恒")
    counters = users.groupby(group).agg(n=("user", "size"), latest=("max_late", "max"),
                                          worst=("ontime_pct", "min")).reset_index()
    merged = df.merge(counters, on=group, validate="one_to_one")
    require(len(merged) == len(df) == len(counters) and merged.users.eq(merged.n).all()
            and np.allclose(merged.worst_pct, merged.worst) and merged.latest.eq(merged.longest).all(),
            "会话汇总异常")
    summary = df.groupby(keys).median(numeric_only=True).drop(columns=["seed","order"])
    summary["schedules"] = df.groupby(keys).size()
    tables["summary"] = summary.reset_index()


SOURCE = ("hardware", "audit", "delivery", "samples", "scores", "sessions")
COMPRESSED = {"audit", "samples", "delivery", "sessions"}


def filename(name):
    return name + (".csv.gz" if name in COMPRESSED else ".csv")


def save_table(df, path):
    import gzip
    data = df.to_csv(index=False, float_format="%.9f", lineterminator="\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=9, mtime=0)
    path.write_bytes(data)


def check_report(folder):
    meta = load(folder / "manifest.json")
    for item, digest in meta["files"].items():
        require(sha(folder / item) == digest, f"结果文件变化 {item}")
    tables = {name: pd.read_csv(folder / filename(name)) for name in SOURCE if filename(name) in meta["files"]}
    require(set(tables["samples"].model) == set(meta["measurements"]), "标定模型不一致")
    aggregate(tables)
    for name in tables.keys() - set(SOURCE):
        saved = pd.read_csv(folder / filename(name))
        pd.testing.assert_frame_equal(tables[name], saved, check_dtype=False, atol=1e-8, rtol=1e-8)
    print(f"已核验 {len(tables['samples']):,} 条标定，{len(tables['links'])} 组复制对照")
    if "scores" in tables:
        scores = tables["scores"]
        print(f"{len(scores)} 次在线回放，计分 {scores.arrivals.sum():,}，全图审计 {scores.audited.sum():,} 帧")


def main():
    from collections import defaultdict
    from supplement import fresh, save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, help="run.py 的输出目录，省略时核查已有汇总")
    parser.add_argument("--out", type=Path, default=HERE / "实测")
    parser.add_argument("--check-policy", action="store_true", help="用预检纯函数核对动作")
    args = parser.parse_args()
    if args.root is not None:
        require(not args.out.exists(), "输出目录应为新路径")
        binary = verify_block(args.root / "bin")
        tables = defaultdict(list)
        meta = calibrations(args.root, tables)
        online_results(args.root, tables, meta, args.check_policy)
        tables = {key: pd.concat(value, ignore_index=True) for key, value in tables.items()}
        aggregate(tables)
        tmp = fresh(args.out.parent, "report")
        for name, df in tables.items():
            save_table(df, tmp / filename(name))
        save(tmp / "manifest.json", {"measurements": meta, "build": binary,
             "checked_policies": args.check_policy, "files": {p.name: sha(p) for p in sorted(tmp.iterdir())}})
        check_report(tmp)
        tmp.rename(args.out)
    else:
        check_report(args.out)


if __name__ == "__main__":
    main()

