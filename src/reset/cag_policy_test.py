"""Synthetic contract tests. Never read holdout images or timings."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from cag_policy import METHODS, fit, require, score_condition


def test_policy():
    rows = []
    resources = []
    for z, L, v, n, m in product((1, 4), (1, 15, 180), (213, 250), (1, 2, 4), METHODS):
        name = f"s{z}d{L}v{v}"
        for r in range(1, 25):
            B = (1 + z + METHODS.index(m) / 10) / n
            U = (1 + z - METHODS.index(m) / 10) / n
            if L == 15:
                B += 500
                U += 500
            rows.append([name, z, L, n, m, r, B, U, 180 / L * (B + (L - 1) * U), B, B, 123 * n, "REGIS"])
        if L != 15:
            for rep in range(3):
                resources.append([name, n, m, rep, 2.2e9, "REGIS", "isolated"])
    training = pd.DataFrame(
        rows,
        columns=[
            "trace",
            "zoom",
            "L",
            "cards",
            "method",
            "round",
            "B",
            "U",
            "total",
            "start_max",
            "peak",
            "wire",
            "model",
        ],
    )
    mem = pd.DataFrame(
        resources, columns=["trace", "cards", "method", "repeat", "process_gpu", "model", "kind"]
    )
    with TemporaryDirectory() as t:
        root = Path(t)
        forecasts = fit(training, mem, root)
        prices = pd.read_csv(root / "training.csv")
        require(
            len(prices) == 48 and prices.B.max() < 6 and prices.U.max() < 6, "intermediate dwell leaked"
        )
        require(
            prices[prices.method.isin(["final", "finalC"])]
            .groupby(["zoom", "cards"])
            .B.nunique()
            .eq(1)
            .all(),
            "B pooling",
        )
        require(forecasts[forecasts.limit_GB == 2].method.eq("abstain").all(), "empty set")
        actual = prices[prices.zoom == 1].copy()
        actual["worst_peak"] = actual.peak
        actual["worst_start_max"] = actual.start_max
        for k in ("total", "wall", "p95", "p99"):
            actual[k] = actual.B
        x = score_condition(actual, forecasts[(forecasts.zoom == 1) & (forecasts.L == 1)])
        require(x[x.limit_GB == 2].no_feasible.all(), "no-feasible status")
        ok = x[(x.strategy == "all") & (x.budget == "none") & (x.limit_GB == 0) & (x.rule == "strict")]
        require(len(ok) == 5 and ok.valid.all() and ok.loss_pct.eq(0).all(), "five metrics")
        actual["gpu_GB"] = 1.0
        y = score_condition(actual, forecasts[(forecasts.zoom == 1) & (forecasts.L == 1)])
        require(y[(y.limit_GB == 2) & (y.budget == "none")].false_reject.all(), "missed feasible set")
        actual["gpu_GB"] = 4.0
        q = score_condition(actual, forecasts[(forecasts.zoom == 1) & (forecasts.L == 1)])
        require(q[(q.limit_GB == 3) & (q.budget == "none")].overrun.all(), "unreported overrun")


if __name__ == "__main__":
    test_policy()
    print("Synthetic selection and feasibility checks passed.")
