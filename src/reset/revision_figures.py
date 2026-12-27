"""Generate manuscript figures from the CUDA frame dumps and paired timings."""

import gzip
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/revision")
dest = Path("docs/第三章小论文/figures")
ink, teal, red = "#18354b", "#087d77", "#c4492e"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "font.size": 11})


def save(name):
    plt.savefig(dest / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close()


fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, i, hidden in zip(axes, [0, 10, 20], ["none", "A+B", "B+C+D"]):
    f = root / f"z2e42{i}.rgba"
    buf = (
        f.read_bytes()
        if f.exists()
        else gzip.decompress(f.with_suffix(".rgba.gz").read_bytes())
    )
    ax.imshow(np.frombuffer(buf, np.uint8).reshape((1080, 1920, 4)))
    ax.set_title(f"Frame {i}   /   hidden: {hidden}")
    ax.axis("off")
save("regis")


def panel(width, height):
    _fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return ax


def box(x, y, label, color=ink, w=1.95):
    ax.text(x, y, label, ha="center", va="center", color=color, weight="bold")
    ax.add_patch(Rectangle((x - w / 2, y - 0.34), w, 0.68, facecolor=color, alpha=0.09))


def arrow(x, y, X, Y):
    ax.annotate(
        "", xy=(X, Y), xytext=(x, y), arrowprops={"arrowstyle": "->", "color": ink}
    )


ax = panel(10, 3.8)
for y, label, row in [
    (3.3, "State", ["t = 0", "t = 1", "t = 2"]),
    (2.55, "GPU A", [4, 6, 6]),
    (1.8, "GPU B", [2, 2, "hidden"]),
    (1.05, "Correct min", [2, 2, 6]),
    (0.3, "Stale A cache", [2, 2, 4]),
]:
    ax.text(0.05, y, label, va="center", weight="bold")
    for j, item in enumerate(row):
        box(
            3.2 + j * 2.7,
            y,
            str(item),
            teal
            if y == 1.05 or (j == 1 and y == 2.55)
            else red
            if j == 2 and y == 0.3
            else ink,
        )
save("occlusion")
ax = panel(10, 3.6)
for i in range(6):
    for j in range(3):
        ax.add_patch(
            Rectangle(
                (i + 0.1, j + 0.25),
                1,
                1,
                ec=ink,
                fc="#f7ddcf" if (i, j) == (1, 1) else "white",
            )
        )
ax.scatter([1.5], [1.7], marker="x", s=90, c=red, lw=3)
ax.scatter([4.75], [2.65], marker="^", s=80, c=teal)
for x, y, w, h, c in [
    (0.6, 1.1, 2.4, 0.95, red),
    (4, 1.9, 1.55, 1.1, teal),
    (3.3, 0.45, 1.8, 0.7, ink),
]:
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=2, ls="--"))
for y, label, color in [
    (2.8, "New candidate → draw", teal),
    (1.8, "Lost winner → rebuild tile", red),
    (0.8, "Unchanged cluster → skip", ink),
]:
    ax.text(6.45, y, label, color=color, va="center")
save("dirty")
ax = panel(11, 2.5)
for y, labels in [
    (1.85, ["Local key", "64-bit diff", "Pack runs", "ID / clear"]),
    (0.55, ["Global min", "Active groups", "Cache patch", "Rebuild key"]),
]:
    for j, label in enumerate(labels):
        x = 1.3 + 2.8 * j
        box(x, y, label, ink if y > 1 else teal, 2.25)
        if j:
            arrow(
                x - 1.65 if y > 1 else x - 1.15, y, x - 1.15 if y > 1 else x - 1.65, y
            )
arrow(9.7, 1.5, 9.7, 0.9)
save("protocol")
g = pd.read_csv(root / "per_gpu.csv")
a = pd.read_csv(root / "pairs.csv")
s = (
    g.query("gpu>0 and batch in ['row','layer']")
    .groupby(["batch", "trace"])[["live", "change"]]
    .mean()
    * 100
)
s["gain"] = (
    a.query("metric=='total' and baseline=='incV'")
    .set_index(["batch", "trace"])
    .saved_pct
)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
for axis, x, title in zip(
    axes, ["live", "change"], ["Nonempty pixels (%)", "Changed keys (%)"]
):
    for part, color in [("row", ink), ("layer", teal)]:
        q = s.loc[part]
        axis.scatter(q[x], q.gain, c=color, label=part, s=42)
    axis.axhline(0, color=red, lw=0.8)
    axis.set(xlabel=title, xscale="log", ylabel="Time saved vs. incV (%)")
    axis.grid(alpha=0.2)
    axis.legend()
save("coverage")

# These maps show the same card and transition in both executions.
from matplotlib.colors import ListedColormap

fig, axes = plt.subplots(1, 3, figsize=(12, 3), layout="constrained")
for ax, name, title in zip(
    axes,
    ["final.mask", "tiles.mask", "final.pixels"],
    ["Lost-winner tiles", "Input-affected tiles", "Changed local keys"],
):
    data = np.fromfile(root / "tiles" / name, dtype=np.uint8)
    if name.endswith("mask"):
        data = np.repeat(np.repeat(1 - data.reshape(34, 60), 32, 0), 32, 1)[:1080]
    else:
        data = data.reshape(1080, 1920)
    ax.imshow(data, cmap=ListedColormap(["#e9eff3", teal]), vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
save("maps")
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
q = pd.read_csv(root / "rounds.csv")
for y, (batch, trace) in enumerate(
    [
        ("fresh", "slow"),
        ("fresh", "medium"),
        ("fresh", "rapid"),
        ("cross", "slow"),
        ("cross", "rapid"),
    ]
):
    z = q[(q.batch == batch) & (q.trace == trace)].pivot(
        index="round", columns="method", values="total"
    )
    diff = z.incV - z.final
    ax.scatter(
        diff,
        y + np.linspace(-0.14, 0.14, len(diff)),
        c=[red if x < 0 else teal for x in diff],
        s=30,
    )
    ax.scatter(diff.median(), y, c=ink, s=55, marker="|")
ax.set_yticks(
    range(5),
    ["REGIS / low", "REGIS / medium", "REGIS / high", "DGM / low", "DGM / high"],
)
ax.axvline(0, color=red, lw=1)
ax.invert_yaxis()
ax.set_xlabel("Paired time saved vs. incV (ms per 180 frames)")
save("paired_review")
