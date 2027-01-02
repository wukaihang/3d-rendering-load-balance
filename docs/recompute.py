"""Reproduce the clustered E5 and paired replay summaries from exported measurements."""

import argparse
import zipfile
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E5 = ROOT / "ch3/results/tables/validation"
CH4 = ROOT / "ch4/results"
LOCKS = [
    "ch3/results/validation/freeze/design.json",
    "ch3/results/validation/prediction/locked.json",
    "ch4/results/supplement/capacity-lock.json",
]
REPLAYS = [
    "model-library-31/paired",
    "model-library-31/feedback75",
    "supplement/capacity",
    "supplement/duration",
]
DRAWS = 100_000


def e5_summary():
    primary = pd.read_csv(E5 / "E5_primary.csv")
    times = pd.read_csv(E5 / "E5_configs.csv")
    times = times.merge(
        primary[["model", "trace", "camera"]].drop_duplicates(),
        on=["model", "trace"],
        validate="many_to_one",
    )
    forecast = pd.read_csv(E5 / "E5_forecast.csv")
    times["config"] = times.cards.astype(str) + "/" + times.method
    chosen = times.merge(forecast, on=["zoom", "L"], validate="many_to_one")
    cells = ["zoom", "L", "model", "camera"]
    fastest = chosen.groupby(cells).total.min()

    def losses(policy):
        t = chosen[chosen.config == chosen[policy]].set_index(cells).total
        assert t.index.is_unique and len(t) == 72
        return 100 * (t / fastest - 1)

    joint = losses("all")
    baseline = losses("eight4")
    reported = primary[primary.metric == "total"].set_index(cells).loss_pct
    np.testing.assert_allclose(joint.sort_index(), reported.sort_index())
    swiss = joint[joint.index.get_level_values("model").isin(["G1", "G2"])]
    print("Swiss mean, hits, count", swiss.mean(), (swiss == 0).sum(), len(swiss))
    budget = pd.read_csv(E5 / "E5_budget_cases.csv")
    two = budget[
        (budget.budget == "peak") & (budget.limit_ms == 2) & (budget.limit_GB == 0)
    ]
    print(
        "2 ms, valid, failed, conditional mean",
        two.valid.sum(),
        two.overrun.sum(),
        two[two.valid].loss_pct.mean(),
    )
    print(joint.groupby(level="model").agg(["mean", "size", lambda x: (x == 0).sum()]))
    print(primary.groupby("metric").loss_pct.agg(["mean", "max"]))
    matrix = pd.concat([joint, baseline, joint - baseline], axis=1)
    print("Joint, fixed-4, paired difference", matrix.mean().values)
    rng = np.random.default_rng(20270102)
    for group in (cells[:2], cells[2:]):
        levels = matrix.groupby(level=group)
        assert levels.size().nunique() == 1
        values = levels.mean().to_numpy()
        indices = rng.integers(len(values), size=(DRAWS, len(values)))
        print(group, np.quantile(values[indices].mean(axis=1), [0.025, 0.975], axis=0))


def paired(frame, baseline="immediate", policy="rolling"):
    t = frame.pivot(index="seed", columns="policy", values=["service_ms", "p99_ms"])
    assert not t.isna().any().any()
    saving = 100 * (1 - t.service_ms[policy] / t.service_ms[baseline])
    diff = t.p99_ms[policy] - t.p99_ms[baseline]
    return np.column_stack((saving, diff))


def interval(values):
    rng = np.random.default_rng(20270102)
    ix = rng.integers(len(values), size=(DRAWS, len(values)))
    samples = np.median(values[ix], axis=1)
    return np.median(values, axis=0), np.quantile(samples, [0.025, 0.975], axis=0)


def summarize(label, values):
    estimate, bounds = interval(values)
    print(
        label,
        len(values),
        estimate,
        bounds.ravel(),
        (values > 0).sum(axis=0),
    )


def sign_test(x):
    n = np.count_nonzero(x)
    k = min((x < 0).sum(), (x > 0).sum())
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def schedule_summary():
    short, first, second, duration = [
        pd.read_csv(CH4 / batch / "summary.csv") for batch in REPLAYS
    ]
    for mode, group in short.groupby("mode"):
        summarize(mode, paired(group))
    tests = []
    for users, frame in [(62, first), (86, second)]:
        roster = pd.read_csv(CH4 / REPLAYS[1 if users == 62 else 2] / "sessions.csv")
        assert len(roster) == users and (frame.frames == users * 3600).all()
        print("1% criterion, complete runs only")
        print(
            frame.assign(passed=frame.users_over_1pct == 0)
            .groupby("policy")
            .passed.agg(["size", "sum"])
        )
        values = paired(frame)
        assert values.shape == (60, 2)
        summarize(users, values)
        tests.extend(sign_test(x) for x in values.T)
        for metric in ("start_p99_ms", "update_p99_ms"):
            split = frame.pivot(index="seed", columns="policy", values=metric)
            diff = split["rolling"] - split["immediate"]
            print(users, metric, diff.median(), "increased", (diff > 0).sum())
    attempts = pd.read_csv(CH4 / "model-library-31/feedback75/attempts.csv")
    (interrupted,) = attempts[attempts.status == "incomplete"].seed
    summarize(f"exclude {interrupted}", paired(first[first.seed != interrupted]))
    summarize("86 vs key", paired(second, "key"))
    order = np.argsort(tests)
    adjusted = np.maximum.accumulate(np.sort(tests) * np.arange(len(tests), 0, -1))
    print(
        "Holm, 62 and 86, saving then P99", np.minimum(1, adjusted[np.argsort(order)])
    )
    for duration_name, block in duration[duration["mode"] == "sync75"].groupby(
        "workload"
    ):
        summarize(duration_name, paired(block))
        print(
            "unpaid / complete",
            *block[block.policy == "rolling"][["unpaid", "complete"]].sum(),
        )
    print("one-sided lower bound", 0.05 ** (1 / 60))
    margin = pd.read_csv(CH4 / "supplement/margin-long/summary.csv")
    for group, frame in [("feedback75", first), *margin.groupby("margin")]:
        summarize(
            f"Feedback off vs on {group}", paired(frame, "rolling", "no_feedback")
        )
    ablation = pd.read_csv(CH4 / "model-library-31/ablation/summary.csv")
    for mode, group in ablation.groupby("mode"):
        for policy in sorted(set(group.policy) - {"rolling"}):
            summarize(f"{mode} {policy} vs rolling", paired(group, "rolling", policy))
    boundary = pd.read_csv(CH4 / "supplement/boundary/summary.csv")
    print("Short runs passing by roster and policy")
    print(
        boundary.assign(ok=boundary.users_over_1pct == 0)
        .groupby(["users", "policy"])
        .ok.sum()
        .unstack()
    )
    replay = pd.read_csv(CH4 / "verification/joint-replay/summary.csv")
    runs = replay[(replay.users == 71) & (replay.layout == "pair")]
    assert len(runs) == 6 and (runs.frames == 71 * 180).all()
    print("71-user short runs passing", (runs.users_over_1pct == 0).sum(), len(runs))
    stream = pd.read_csv(CH4 / "verification/stream-replay/summary.csv")
    print(
        stream.groupby("mode")[
            ["admitted", "rejected", "passed_users", "late", "on_time"]
        ].sum()
    )


def verify_counts():
    cards = pd.read_csv(CH4 / "verification/cards.csv")
    groups = cards.groupby(["model", "view", "begin"])
    assert len(groups) == 16 and (groups.frames.sum() == 180).all()
    assert (groups["rank"].nunique() == 4).all()
    print(cards[["frames", "edges", "errors"]].sum())
    assert cards.frames.sum() == 2880 and cards.errors.sum() == 0
    e4 = pd.read_csv(E5 / "inventory.csv")[["isolated", "history"]].sum()
    print("E4 isolated, histories, total", *e4, e4.sum())
    plans = pd.read_csv(CH4 / "verification/joint.csv")
    print(
        plans[
            (plans.method == "optimal")
            & (plans.quota_mb == 12000)
            & (plans.total_limit > 40e9)
        ][["layout", "users", "total_bytes", "empty_side"]]
    )
    for name in LOCKS:
        if (ROOT / name).exists():
            print(name, sha256((ROOT / name).read_bytes()).hexdigest())


def package():
    inputs = [
        Path(__file__),
        E5 / "inventory.csv",
        *(
            E5 / ("E5_" + table + ".csv")
            for table in ("primary", "forecast", "configs", "budget_cases")
        ),
        CH4 / "verification/cards.csv",
        CH4 / "model-library-31/ablation/summary.csv",
        CH4 / "verification/joint.csv",
        CH4 / "model-library-31/feedback75/attempts.csv",
        CH4 / REPLAYS[1] / "sessions.csv",
        CH4 / REPLAYS[2] / "sessions.csv",
        *(
            CH4 / batch / "summary.csv"
            for batch in [
                *REPLAYS,
                "supplement/margin-long",
                "supplement/margin",
                "supplement/boundary",
                "model-library-31/fixed",
                "model-library-31/balanced",
                "model-library-31/confirm75",
                "verification/joint-replay",
                "verification/stream-replay",
            ]
        ),
        *(ROOT / name for name in LOCKS[1:]),
    ]
    files = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in inputs}
    files["README.txt"] = """地质模型可见性与视图调度实验复算资料

在解压目录中使用 Python 3、NumPy 和 pandas 运行
    python3 docs/recompute.py
可选校验命令
    sha256sum -c SHA256SUMS

第三章
inventory.csv 记录独立测量及保留容量的测量次数。E5 的四个表给出预选、逐配置计时、各指标损失和约束筛选结果。以 20270102 为随机种子，按决策组及场景与相机组合分别重采样 100000 次。三列依次表示联合预选损失、固定四卡预选损失（%）及配对差（百分点）。

第四章
verification 记录核验帧次与放置结果。paired、feedback75、capacity 和 duration 目录中的 summary.csv 依次用于五档短测、62 人长测、86 人长测和变段长短测。另附消融、71 人短测、固定与均衡放置、单策略长测、安全余量、并发边界及持续到达汇总。key、immediate、rolling 分别表示单键、仅段首和逐周期。各组配对统计先给出配对数，再给出节时率中位数（%）与响应 P99 差中位数（ms），随后按下限、上限顺序各列两项统计量，最后为两项取正值的配对数。正节时率表示节时，正 P99 差表示响应变慢。首轮中断见 attempts.csv，完整配对使用整组重测值，并另算删除该种子的结果。

本包用于从导出的计时和核验记录重算统计量。附录 U 列出三项本地冻结记录的原始摘要。包内含预选及负载点冻结文件，省略含主机标识的原始设计文件。原始栅格和 GPU 运行环境需另行准备。
""".encode()
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    path = ROOT / "docs/匿名复算包.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0))
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", action="store_true", help="also rebuild the anonymous zip"
    )
    if parser.parse_args().package:
        package()
    verify_counts()
    e5_summary()
    schedule_summary()
