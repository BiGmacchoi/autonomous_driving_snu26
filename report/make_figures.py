"""Build report charts from the frozen experiment artifacts."""

from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "gostop_v3" / "runs"
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelcolor": "#222222",
    "axes.edgecolor": "#888888",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "grid.color": "#dddddd",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


def read_csv(name):
    with (RUNS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = read_csv("comparison_baselines_by_type.csv")
types = ["free", "jam", "accident", "cctv", "platoon"]
labels = ["Free flow", "Congestion", "Accident", "CCTV zone", "Slow platoon"]


def values(policy):
    by_type = {r["subset"].split(":")[1]: r for r in rows if r["policy"] == policy}
    return np.array([int(by_type[t]["success_n"]) for t in types])


baseline = values("current_gap")
ours = values("ppo_bc_dagger_r2")
y = np.arange(len(types))
fig, ax = plt.subplots(figsize=(8.4, 2.0), dpi=180)
fig.subplots_adjust(left=.16, right=.985, bottom=.25, top=.97)
ax.barh(y + .17, baseline, height=.32, label="Current-gap baseline", color="#aaaaaa")
ax.barh(y - .17, ours, height=.32, label="Final PPO + safety rule", color="#111111")
for i, (c, o) in enumerate(zip(baseline, ours)):
    ax.text(c + 1, i + .17, str(c), va="center", fontsize=8, color="#444444")
    ax.text(o + 1, i - .17, str(o), va="center", fontsize=8, color="#111111")
ax.set(yticks=y, yticklabels=labels, xlim=(0, 108), xlabel="Clean successes / 100 cases")
ax.invert_yaxis()
ax.set_xticks(np.arange(0, 101, 20))
ax.grid(axis="x", linewidth=.7)
ax.set_axisbelow(True)
fig.savefig(ASSETS / "success_by_situation.png", bbox_inches="tight", pad_inches=.05)
plt.close(fig)
