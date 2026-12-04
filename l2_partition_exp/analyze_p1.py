import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
data = np.concatenate([
    np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    for path in sorted(root.glob("p1_seed*.csv"))
])
sizes = np.unique(data["mib"])
seeds = np.unique(data["seed"])
modes = {
    "mixed": ("Mixed ownership", "#4676a3", "o"),
    "contiguous_half": ("Contiguous halves", "#858a91", "s"),
    "address_home": ("Measured address home", "#087e6b", "D"),
    "address_remote": ("Swapped address home", "#c26c41", "^"),
}

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(10.4, 5.7), layout="constrained")
with (root / "p1_summary.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["mib", "mode", "median_gb_s", "min_run_median",
                     "max_run_median", "local_address_pct", "agreed_address_pct"])
    for mode, (label, color, marker) in modes.items():
        median, low, high = [], [], []
        for size in sizes:
            rows = data[(data["mode"] == mode) & (data["mib"] == size)]
            batch = [np.median(rows[rows["seed"] == seed]["gb_s"]) for seed in seeds]
            median.append(np.median(batch))
            low.append(min(batch))
            high.append(max(batch))
            writer.writerow([size, mode, round(median[-1], 3), round(low[-1], 3),
                             round(high[-1], 3), rows[0]["local_pct"],
                             rows[0]["agreed_addresses_pct"]])
        ax.plot(sizes, np.array(median) / 1000, lw=2, color=color,
                marker=marker, label=label)
        ax.fill_between(sizes, np.array(low) / 1000, np.array(high) / 1000,
                        color=color, alpha=.13)
ax.set_xticks(sizes)
ax.set_xlabel("Working set (MiB)")
ax.set_ylabel("Effective payload bandwidth (TB/s)")
ax.set_ylim(.9, 2.85)
ax.set_title("A100 · L2 locality in repeated reads", loc="left", fontsize=18, fontweight="bold")
ax.legend(loc="upper right", frameon=True)
ax.text(.02, .04, "96 active SMs · 24 passes · bands show two run medians",
        transform=ax.transAxes, color="#404b58", fontsize=9)
fig.savefig(root / "p1_bandwidth.png", dpi=190)
