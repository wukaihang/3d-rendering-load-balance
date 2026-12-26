"""Offline decision replay. No CUDA concurrency or bandwidth claims."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from policy import LIMIT, PERIOD

out = Path(sys.argv[1])
BANDWIDTH_B_PER_MS = 10 * 1024 * 1024


def read(name):
    p = out / (name + ".csv")
    return pd.read_csv(p if p.exists() else str(p) + ".gz")


def save(name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.9g")


def passes(a):
    p = np.percentile(a, 95, axis=1)
    late = (a > LIMIT).mean(axis=1)
    return int(((p <= LIMIT) & (late <= 0.05)).all()), max(p), max(late)


def risk(pilot, n):
    """Preserve joint four-card timing shocks within six-frame windows.

    Compare the observed rescue plan and fixed pairs. Reject if either the
    aggregate failure risk or transfer/queue opportunity cost is too high.
    """
    estimates = []
    count = int(pilot.frame.max()) + 1
    # Resample aligned six-frame windows across all tenants. The last
    # partial window is truncated to preserve the original request count.
    chunks = (count + 5) // 6
    windows = [
        list(pilot[(pilot.frame // 6) == i].sort_values("dispatch").itertuples())
        for i in range(count // 6)
    ]
    rng = np.random.default_rng(814 + n)
    for indices in rng.integers(0, len(windows), (64, chunks)):
        busy = [0.0] * 4
        latency = np.zeros((n, count))
        arrivals = []
        for j, k in enumerate(indices):
            shift = (j - int(k)) * 6 * PERIOD
            for r in windows[k]:
                f = j * 6 + r.frame % 6
                if f < count:
                    arrivals.append(
                        (
                            r.dispatch + shift,
                            r.gpu,
                            r.tenant,
                            f,
                            r.end - r.start,
                            r.due + shift,
                        )
                    )
        for at, g, t, f, ms, due in sorted(arrivals):
            busy[g] = max(busy[g], at) + ms
            latency[t, f] = busy[g] - due
        assert np.all(latency > 0)
        estimates.append(passes(latency))
    return np.mean(np.array(estimates)[:, 0]), np.median(estimates, axis=0)[1:]


def admission(source, first=41):
    # Train on one seed, with all four service queues intact. Predict another
    # run by replaying joint (arrival, dispatch delay, service + readback)
    # samples and the actual copy schedule of the pilot.
    results = []
    if first == 51:
        uploads = pd.concat([read(p + "_copies") for p in ["full", "lower"]])
        uploads = uploads[
            (uploads.kind == "demand")
            & (uploads.method == "rescue")
            & (uploads.seed == first)
        ]
        loads = (uploads.ready - uploads.start).groupby(uploads.n).median().to_dict()
    else:
        loads = {}
    for (mix, n), group in source.groupby(["mix", "n"]):
        pilot = group[(group.seed == first) & (group.method == "rescue")].sort_values(
            "dispatch"
        )
        fixed = group[(group.seed == first) & (group.method == "pair")]
        success, (pred, tail) = risk(pilot, n)
        alt, (alt_pred, alt_tail) = risk(fixed, n)
        # Transfer and externality already influence the pilot dispatch and
        # service times. Require positive net rescue on the training seed too.
        net = (fixed.ms > LIMIT).sum() - (pilot.ms > LIMIT).sum()
        pick = "rescue" if net > 0 and success > alt else "pair"
        if pick == "pair":
            success, pred, tail = alt, alt_pred, alt_tail
        services = pilot.end - pilot.start
        costs = services.groupby([pilot.gpu, pilot.block]).mean().to_dict()
        mean_service = services.mean()
        # Apply the capacity baseline FIFO recurrence to the measured
        # routes. Retain the state median, jitter and serial miss penalty.
        draws = services.groupby(pilot.state % 16).median().to_dict()
        jitter = services.std(ddof=0) / mean_service
        load = loads.get(n, 0.0)
        rng = np.random.default_rng(0)
        for policy in ["fifo", "state", "capacity", "joint", "risk", "risk_fixed"]:
            latency = np.zeros((n, int(pilot.frame.max()) + 1))
            busy = [0.0] * 4
            for r in pilot.sort_values(
                "dispatch" if policy == "joint" else "due"
            ).itertuples():
                g = r.gpu
                at = r.due
                ms = mean_service if policy == "fifo" else costs[g, r.block]
                if policy == "capacity":
                    mu = draws[r.state % 16]
                    ms = max(0, rng.normal(mu, mu * jitter)) + (
                        load if r.block >= 16 else 0
                    )
                if policy == "joint":
                    at = r.dispatch
                    ms = r.end - r.start
                busy[g] = max(busy[g], at) + ms
                latency[r.tenant, r.frame] = busy[g] - r.due
            admit, p95, late = passes(latency)
            method = "rescue"
            if policy == "risk":
                admit, p95, late, method = int(success >= 0.95), pred, tail, pick
            if policy == "risk_fixed":
                admit, p95, late, method = int(alt >= 0.95), alt_pred, alt_tail, "pair"
            for seed in [first + 1, first + 2]:
                hold = group[(group.seed == seed) & (group.method == method)].pivot(
                    index="tenant", columns="frame", values="ms"
                )
                ok, actual, worst = passes(hold.to_numpy())
                results.append(
                    {
                        "mix": mix,
                        "n": n,
                        "seed": seed,
                        "policy": policy,
                        "placement": method,
                        "admit": admit,
                        "p95": p95,
                        "late": late,
                        "actual_pass": ok,
                        "actual_p95": actual,
                        "actual_late": worst,
                    }
                )
    save("admission" if first == 41 else "sweep_admission", results)


def simulate(source):
    # A 600-frame foreground session borrows cards from recorded background
    # queues. Use common service samples and resident routing across arms.
    names = ["single", "dual", "H1", "skip"]
    counts = [1, 2, 4, 4]
    train = read("cells")
    train = train[(train.trace == "W6") & (train.zoom == 1) & (train["round"] > 0)]
    initial = []
    for m in names:
        z = train[train.method == m]
        initial.append(
            [
                z.raster_ms.mean(),
                z.remote_B.mean(),
                (
                    z.ms - z.raster_ms - z.build_ms - z.remote_B / BANDWIDTH_B_PER_MS
                ).mean(),
            ]
        )
    rebuild = train[train.build_ms.gt(0) & train.method.eq("skip")].build_ms.mean()
    summary = []
    other_records = []
    log = []
    for model, segment in [("cells", "W5"), ("tile", "holdout"), ("extra", "W6")]:
        raw = read(model)
        for rep in [1, 2, 3]:
            data = raw[(raw.trace == segment) & (raw.zoom == 1) & (raw["round"] == rep)]
            arms = [data[data.method == m].sort_values("frame") for m in names]
            timing = np.array([z.ms.to_numpy() for z in arms]).T
            features = np.array(
                [
                    np.stack(
                        [
                            z.raster_ms,
                            z.remote_B,
                            z.ms
                            - z.raster_ms
                            - z.build_ms
                            - z.remote_B / BANDWIDTH_B_PER_MS,
                        ],
                        axis=1,
                    )
                    for z in arms
                ]
            ).transpose(1, 0, 2)
            background = source[
                (source.n == 16)
                & (source.mix == "surprise")
                & (source.seed == 40 + rep)
            ]
            events = [
                (r.due + k * 24 * PERIOD, int(r.gpu), r.end - r.start, r.tenant)
                for k in range(25)
                for r in background.itertuples()
            ]
            events.extend((i * PERIOD, -1, i, -1) for i in range(600))
            for policy in names + [
                "rho",
                "always",
                "previous",
                "adaptive",
                "oracle",
                "idle",
            ]:
                busy = [0.0] * 4
                foreground = []
                other = []
                last = 0
                averages = np.array(initial)
                streak = 0
                for due, g, d, t in sorted(events):
                    if g >= 0:
                        busy[g] = max(busy[g], due) + d
                        other.append((t, busy[g] - due))
                        other_records.append(
                            (model, segment, rep, policy, t, g, due, d, busy[g])
                        )
                        continue
                    if policy == "idle":
                        continue
                    i = int(d)
                    wait = np.maximum(np.array(busy) - due, 0)
                    queue = np.array([max(wait[:k]) for k in counts])
                    base = (
                        averages[:, 0]
                        + averages[:, 1] / BANDWIDTH_B_PER_MS
                        + averages[:, 2]
                    )

                    # Estimate externality in ms by the residual service at
                    # the next background arrival, 16 tenants across four cards.
                    def loss(cost, queue=queue, wait=wait):
                        return np.array(
                            [
                                sum(
                                    min(v, v * v * 2 / PERIOD)
                                    for v in (queue[j] + cost[j] - wait[:k])
                                )
                                for j, k in enumerate(counts)
                            ]
                        )

                    penalty = np.array([0.0, 0.0, 0.0, rebuild if last != 3 else 0.0])
                    predicted = base.copy()
                    predicted[3] += rebuild / max(1, min(60, streak + 1))
                    objective = predicted + queue + loss(predicted)
                    if policy in names:
                        j = names.index(policy)
                    elif policy == "rho":
                        j = (
                            2
                            if averages[2, 1] / BANDWIDTH_B_PER_MS < 0.75 * base[0]
                            else 0
                        )
                    elif policy == "always":
                        j = 2
                    elif policy == "previous":
                        j = int(np.argmin(timing[i - 1])) if i else 0
                    elif policy == "oracle":
                        j = int(
                            np.argmin(
                                timing[i] + penalty + queue + loss(timing[i] + penalty)
                            )
                        )
                    else:
                        j = int(np.argmin(objective))
                    elapsed = timing[i, j] + (
                        penalty[j] if i and policy not in names else 0
                    )
                    for gpu in range(counts[j]):
                        busy[gpu] = due + queue[j] + elapsed
                    foreground.append(queue[j] + elapsed)
                    log.append(
                        [
                            model,
                            segment,
                            rep,
                            policy,
                            i,
                            names[j],
                            *averages[j],
                            streak,
                            queue[j],
                            loss(predicted)[j],
                            predicted[j],
                            foreground[-1],
                        ]
                    )
                    averages = 0.9 * averages + 0.1 * features[i]
                    streak = streak + 1 if timing[i, 3] < rebuild else 0
                    last = j
                a = np.array(sorted(other))[:, 1].reshape(16, -1)
                ok, p95, late = passes(a)
                if foreground:
                    ok *= passes(np.array([foreground]))[0]
                p95s = np.percentile(a, 95, axis=1)
                summary.append(
                    {
                        "model": model,
                        "trace": segment,
                        "rep": rep,
                        "policy": policy,
                        "passed": ok,
                        "foreground": sum(foreground),
                        "other": a.sum(),
                        "worst_other": p95,
                        "worst_p99": np.percentile(a, 99, axis=1).max(),
                        "fairness": p95s.max() / p95s.min(),
                        "late": late,
                    }
                )
    df = pd.DataFrame(summary)
    idle = df[df.policy == "idle"].set_index(["model", "rep"]).other
    df["external_ms"] = [r.other - idle[r.model, r.rep] for r in df.itertuples()]
    df["net_cost"] = df.foreground + df.external_ms
    save("joint", df)
    pd.DataFrame(
        other_records,
        columns=[
            "model",
            "trace",
            "rep",
            "policy",
            "tenant",
            "gpu",
            "due",
            "service",
            "end",
        ],
    ).to_csv(
        out / "joint_background.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "compresslevel": 2},
    )

    pd.DataFrame(
        log,
        columns=[
            "model",
            "trace",
            "rep",
            "policy",
            "frame",
            "choice",
            "raster",
            "bytes",
            "sync",
            "stable",
            "queue",
            "loss",
            "prediction",
            "latency",
        ],
    ).to_csv(out / "joint_frames.csv.gz", index=False, float_format="%.9g")


sources = pd.concat([read(p + "_requests") for p in ["hot", "edge"]])
sources = sources[sources.method.isin(["rescue", "pair"])].copy()
sources["ms"] = sources.end - sources.due
admission(sources)
simulate(sources[sources.method == "rescue"])

# Compare each adaptive replay with the corresponding fixed or feedback run.
joint = read("joint")
paired = []
for (model, tr), d in joint.groupby(["model", "trace"]):
    pivot = d.pivot(index="rep", columns="policy", values="net_cost")
    for policy in pivot:
        if policy in ("idle", "adaptive"):
            continue
        x = (pivot.adaptive - pivot[policy]).to_numpy()
        sample = np.random.default_rng(815).choice(x, (20000, len(x)))
        lo, hi = np.percentile(np.median(sample, axis=1), [2.5, 97.5])
        paired.append(
            {
                "model": model,
                "trace": tr,
                "baseline": policy,
                "difference": np.median(x),
                "low": lo,
                "high": hi,
                "wins": (x < 0).sum(),
            }
        )
save("joint_pairs", paired)

physical = pd.concat([read(p + "_requests") for p in ["full", "lower"]])
physical = physical[physical.method.isin(["rescue", "pair"])].copy()
physical["ms"] = physical.end - physical.due
admission(physical, 51)
