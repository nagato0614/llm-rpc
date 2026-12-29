"""Build a position plot from export.py output. Requires matplotlib."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(sys.argv[2])
rows = {}
for line in (Path(sys.argv[1]) / "positions.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows.setdefault(r["mode"], []).append(r)
pos = json.loads((root / "by-position.json").read_text())
colors = ["#265983", "#de693c", "#007963", "#a63b68", "#6951a0", "#4d6363", "#ae7620"]


def plot(name, tags, aggregate):
    if not tags:
        return
    fig, axes = plt.subplots(
        3, 1, figsize=(13, 7), height_ratios=[3, 2, 2], sharex=True
    )
    fig.subplots_adjust(left=0.095, right=0.97, top=0.86, bottom=0.105, hspace=0.19)
    ax, bx, cx = axes
    n = len(rows[tags[0]])
    for j, tag in enumerate(tags):
        data = rows[tag]
        color = colors[j % len(colors)]
        for pane, key in [(ax, "kl"), (bx, "dp")]:
            pane.plot(
                range(n),
                [x[key] for x in data],
                lw=1.4,
                color=color,
                label=tag,
                alpha=0.9,
            )
        if not aggregate:
            cx.scatter(
                [x["pos"] for x in data if x["flip"]],
                [j] * sum(x["flip"] for x in data),
                s=21,
                color=color,
            )
    if aggregate:
        ax.plot(
            range(n),
            [v["kl"] for v in pos],
            lw=1,
            color="#232638",
            ls="--",
            label="19-candidate mean",
        )
        cx.bar(range(n), [v["flips"] for v in pos], width=1.3, color="#265983")
        for r in pos:
            if r["flips"]:
                cx.text(
                    r["pos"], r["flips"] + 0.6, str(r["flips"]), ha="center", fontsize=9
                )
        cx.set_ylim(0, 20)
        cx.set_ylabel("Top-1 flips\n(out of 19)")
        for i in (8, 42, 124):
            for pane in axes:
                pane.axvline(i, color="#aa8357", alpha=0.45, lw=1, zorder=0)
            ax.text(
                i,
                1.015,
                str(i),
                transform=ax.get_xaxis_transform(),
                ha="center",
                color="#986d3e",
            )
    else:
        cx.set_yticks(range(len(tags)), tags)
        cx.set_ylim(-0.5, len(tags) - 0.5)
        cx.set_ylabel("Top-1 flips")
    ax.set_ylabel("KL (nats)")
    ax.set_ylim(bottom=0)
    if not any(x["kl"] for t in tags for x in rows[t]):
        ax.set_ylim(-0.0001, 0.001)
    bx.set_ylabel("Fixed ID\nprobability change")
    bx.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    bx.axhline(0, color="#474f69", lw=0.7)
    cx.set_xlim(-2, n + 1)
    cx.set_xticks([*range(0, n, n // 16), n - 1])
    cx.set_xlabel("Prediction index (zero-based)")
    for pane in axes:
        pane.spines[:].set_visible(False)
        pane.grid(axis="y", color="#dde3eb", lw=0.7)
        pane.tick_params(length=0, pad=6)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.085), ncol=7, frameon=False)
    fig.suptitle(
        f"Nano MXFP4   /   {name}   /   {n} fixed predictions vs S0",
        x=0.095,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#23394d",
    )
    fig.savefig(root / (name + ".png"), dpi=150)
    plt.close(fig)


plot("L2", ["B", "Mean9", "Miss2", "Probe7"], True)
plot(
    "stable",
    [x for x in ("R1a", "R2b", "R2c", "R5", "R6", "R6c", "R7") if x in rows],
    False,
)
plot("stable-8192", [tag for tag, v in rows.items() if len(v) == 256], False)
