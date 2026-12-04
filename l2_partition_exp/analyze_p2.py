import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parent
rows = np.concatenate([
    np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    for path in sorted(root.glob("p2_[0-9]*_seed*.csv"))
])
sizes = np.unique(rows["m"])
seeds = np.unique(rows["seed"])
modes = {
    "original": "Original k26",
    "persistent_global": "Global queue",
    "persistent_dual_mixed": "Two queues, mixed",
    "persistent_partition_m": "Split M",
    "persistent_partition_n": "Split N",
    "persistent_partition_m_flip": "Split M, swapped",
    "persistent_partition_n_flip": "Split N, swapped",
}

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, len(sizes), figsize=(11.5, 5.1), layout="constrained", sharey=True)
with (root / "p2_summary.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["size", "mode", "median_ms", "min_run_median_ms", "max_run_median_ms",
                     "delta_vs_original_pct", "delta_vs_persistent_dual_pct"])
    for ax, size in zip(axes, sizes):
        y = rows[rows["m"] == size]

        def run_medians(mode):
            return np.array([np.median(y[(y["mode"] == mode) & (y["seed"] == seed)]["ms"])
                             for seed in seeds])

        base_ms = run_medians("original")
        dual_ms = run_medians("persistent_dual_mixed")
        for i, mode in enumerate(modes):
            trial = run_medians(mode)
            delta = (trial / base_ms - 1) * 100
            settled = np.median(delta)
            color = "#425a72" if i < 3 else "#168570"
            ax.barh(i, settled, color=color, height=.57)
            ax.scatter(delta, [i] * len(delta), marker="|", color="#202c39", zorder=3)
            ax.text(settled + .15, i, f"{settled:+.2f}%", va="center", fontsize=9)
            writer.writerow([size, mode, round(float(np.median(trial)), 6),
                             round(float(trial.min()), 6), round(float(trial.max()), 6),
                             round(float(settled), 4),
                             round(float(np.median((trial / dual_ms - 1) * 100)), 4)])
        ax.set_yticks(list(range(len(modes))), list(modes.values()))
        ax.set_xlim(-.15, 10.5)
        ax.set_title(f"{size}³")
        ax.set_xlabel("Latency change vs. original k26 (%)")
axes[0].invert_yaxis()
fig.suptitle("A100 FP32 GEMM · Locality gain does not pay for persistent scheduling",
             fontsize=16, fontweight="bold")
fig.savefig(root / "p2_gemm.png", dpi=190)
