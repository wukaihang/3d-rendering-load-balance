"""Locked E2 calibration and E5 scoring rules. No evaluation data enter fit()."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("V", "final", "finalC", "list", "listH", "sorted", "sortedH", "top4HC")
SIX = ("final", "finalC", "list", "sorted", "sortedH", "top4HC")
METRICS = ("total", "wall", "p95", "p99", "peak")
TOLERANCES = (0.5, 1, 2, 5)
DWELLS = (1, 5, 10, 15, 30, 90)
STRATEGIES = ("fixed1", "fixed4", "pair4", "six4", "eight4", "all")
BUDGETS = (("none", 0.0),) + tuple(product(("start_max", "peak"), (1.0, 2.0, 5.0)))
MEMORY = (0.0, 2.0, 2.5, 3.0)
GROUP = ["model", "trace", "zoom", "L"]
ARM = ["cards", "method"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(x, path):
    x.to_csv(path, index=False, float_format="%.17g")


def fit(rounds, resources, out):
    """Fit only the two REGIS endpoints. The middle dwell is a diagnostic."""
    out = Path(out)
    x = rounds[(rounds.model == "REGIS") & rounds.trace.str.fullmatch(r"s[14]d(1|15|180)v(213|250)")].copy()
    key = ["zoom", "L", "round", *ARM]
    require(len(x) == 12 * 24 * 24 and x.groupby(key).size().eq(2).all(), "incomplete start pairs")
    totals = x.groupby(key)[["total", "U", "B", "wire"]].mean().reset_index()
    one = totals[totals.L == 1].copy()
    same = one[one.method.isin(["final", "finalC"])].pivot(
        index=["zoom", "cards", "round"], columns="method", values=["B", "wire"]
    )
    require(
        same.wire.final.eq(same.wire.finalC).all() and len(same) == 6 * 24, "different wire on same path"
    )
    spread = same.B.copy()
    spread["symmetric_error"] = 2 * (spread.final - spread.finalC).abs() / (spread.final + spread.finalC)
    spread["shared_B"] = (spread.final + spread.finalC) / 2
    epsilon = spread.groupby(level=["zoom", "cards"]).symmetric_error.median().median()
    save(spread.reset_index(), out / "same_path.csv")
    one = one.join(spread.shared_B, on=["zoom", "cards", "round"])
    one["cost"] = one.B.where(~one.method.isin(["final", "finalC"]), one.shared_B)
    by = ["zoom", *ARM]
    parameters = one.groupby(by).cost.median().to_frame("B")
    parameters["U"] = totals[totals.L == 180].groupby(by).U.median()
    endpoints = x[x.L.isin([1, 180])]
    parameters = parameters.join(endpoints.groupby(by)[["start_max", "peak"]].max())
    isolated = resources[
        (resources.kind == "isolated") & resources.trace.isin(endpoints.trace.unique())
    ].copy()
    require(len(isolated) == 8 * 24 * 3 and set(isolated.model) == {"REGIS"}, "training resource census")
    isolated["zoom"] = isolated.trace.str[1].astype(int)
    parameters["gpu_GB"] = isolated.groupby(by).process_gpu.max() / 1e9
    require(parameters.shape == (48, 5) and (parameters > 0).all().all(), "training domains")
    parameters["epsilon"] = epsilon
    parameters["calibration_ms"] = endpoints.groupby(by).total.sum()
    save(parameters.reset_index(), out / "training.csv")
    diag = parameters.join(totals[totals.L == 15].groupby(by).total.median())
    diag["predicted"] = 12 * (diag.B + 14 * diag.U)
    diag["signed_ms"] = diag.predicted - diag.total
    diag["signed_pct"] = 100 * diag.signed_ms / diag.total
    save(diag.reset_index(), out / "residual15.csv")
    prediction = pd.concat([parameters.assign(L=L).reset_index() for L in DWELLS], ignore_index=True)
    prediction["predicted"] = (180 / prediction.L) * (prediction.B + (prediction.L - 1) * prediction.U)
    save(prediction, out / "predictions.csv")
    rows = []
    for (zoom, L), d in prediction.groupby(["zoom", "L"]):
        arms = d.to_dict("records")
        for metric, limit in BUDGETS:
            for gb in MEMORY:
                allowed = [
                    a for a in arms if (not limit or a[metric] <= limit) and (not gb or a["gpu_GB"] <= gb)
                ]
                for strategy in STRATEGIES:
                    options = [a for a in allowed if eligible(strategy, a["cards"], a["method"])]
                    for rule in ("strict", "practical"):
                        # Same path at L=1. Keep the name of a restricted
                        # candidate when its equivalent is outside that set.
                        candidates = options
                        if L == 1:
                            plain = {a["cards"] for a in options if a["method"] == "final"}
                            candidates = [
                                a for a in options if a["method"] != "finalC" or a["cards"] not in plain
                            ]
                        best = choose(candidates, epsilon if rule == "practical" else 0.0)
                        rows.append(
                            [
                                zoom,
                                L,
                                metric,
                                limit,
                                gb,
                                strategy,
                                rule,
                                len(options),
                                best["cards"] if best else 0,
                                best["method"] if best else "abstain",
                                best["predicted"] if best else np.nan,
                            ]
                        )
    result = pd.DataFrame(
        rows,
        columns=[
            "zoom",
            "L",
            "budget",
            "limit_ms",
            "limit_GB",
            "strategy",
            "rule",
            "eligible",
            "cards",
            "method",
            "predicted",
        ],
    )
    save(result, out / "forecast.csv")
    return result


def eligible(strategy, n, m):
    if strategy == "fixed1":
        return n == 1 and m == "sortedH"
    if strategy == "fixed4":
        return n == 4 and m == "final"
    if strategy == "pair4":
        return n == 4 and m in ("finalC", "sortedH")
    if strategy == "six4":
        return n == 4 and m in SIX
    if strategy == "eight4":
        return n == 4
    if strategy == "all":
        return True
    raise ValueError(strategy)


def choose(options, eps):
    if not options:
        return None
    threshold = min(a["predicted"] for a in options) * (1 + eps)
    return min(
        (a for a in options if a["predicted"] <= threshold),
        key=lambda a: (a["B"], a["cards"], METHODS.index(a["method"])),
    )


def score_condition(d, choices):
    """One selected arm, five independent oracle denominators, no outcome-driven reselection."""
    records = []
    require(len(d) == 24 and len(d.groupby(ARM)) == 24, "missing candidate")
    arms = d.to_dict("records")
    lookup = {(a["cards"], a["method"]): a for a in arms}
    require(len(choices) == len(BUDGETS) * len(MEMORY) * len(STRATEGIES) * 2, "forecast coverage")
    for (budget, limit, gb), c in choices.groupby(["budget", "limit_ms", "limit_GB"]):
        feasible = [
            a
            for a in arms
            if (not limit or a["worst_" + budget] <= limit) and (not gb or a["gpu_GB"] <= gb)
        ]
        for scope in ("all", "four"):
            domain = [a for a in feasible if scope == "all" or a["cards"] == 4]
            metrics = METRICS if not limit and not gb else ["total"]
            for metric in metrics:
                oracle = min(domain, key=lambda a: a[metric]) if domain else None
                for choice in c.itertuples():
                    if scope == "four" and choice.strategy in ("fixed1", "all"):
                        continue
                    chosen = lookup.get((choice.cards, choice.method))
                    require((chosen is None) == (choice.method == "abstain"), "invalid selection")
                    own = sum(eligible(choice.strategy, a["cards"], a["method"]) for a in domain)
                    ok = chosen is not None and chosen in domain
                    over = chosen is not None and not ok
                    S = chosen[metric] if chosen else np.nan
                    O = oracle[metric] if oracle else np.nan
                    records.append(
                        [
                            scope,
                            choice.strategy,
                            choice.rule,
                            budget,
                            limit,
                            gb,
                            metric,
                            len(domain),
                            own,
                            choice.eligible,
                            choice.cards,
                            choice.method,
                            choice.predicted,
                            chosen is not None,
                            not domain,
                            chosen is None and own > 0,
                            over,
                            ok,
                            oracle["cards"] if oracle else 0,
                            oracle["method"] if oracle else "none",
                            S,
                            O,
                            S - O if ok else np.nan,
                            100 * (S / O - 1) if ok else np.nan,
                        ]
                    )
    return pd.DataFrame(
        records,
        columns=[
            "scope",
            "strategy",
            "rule",
            "budget",
            "limit_ms",
            "limit_GB",
            "metric",
            "feasible",
            "own_feasible",
            "predicted_feasible",
            "cards",
            "method",
            "predicted",
            "selected",
            "no_feasible",
            "false_reject",
            "overrun",
            "valid",
            "oracle_cards",
            "oracle_method",
            "S",
            "O",
            "extra_ms",
            "loss_pct",
        ],
    )


def summarize(x):
    z = x[x.valid]
    weights = z.frames.to_numpy()
    n = len(z)
    r = {
        "conditions": len(x),
        "selected": x.selected.sum(),
        "valid": n,
        "no_feasible": x.no_feasible.sum(),
        "false_reject": x.false_reject.sum(),
        "overrun": x.overrun.sum(),
        "first": z.loss_pct.eq(0).sum(),
        "twice": z.loss_pct.gt(100).sum(),
        "mean_pct": z.loss_pct.mean(),
        "frame_weighted": np.average(z.loss_pct, weights=weights) if n else np.nan,
        "suite_pct": 100 * (z.S.sum() / z.O.sum() - 1) if n else np.nan,
        "mean_ms": z.extra_ms.mean(),
        "worst_pct": z.loss_pct.max(),
        "worst_ms": z.extra_ms.max(),
    }
    if n:
        worst = z.nlargest(1, "loss_pct").iloc[0]
        r["worst_case"] = worst.model + "/" + worst.trace
    for t in TOLERANCES:
        r["within_" + str(t)] = z.loss_pct.le(t).sum()
    return pd.Series(r)
