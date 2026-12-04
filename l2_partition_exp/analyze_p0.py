import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
names = ["first_cycles_per_load", "second_cycles_per_load", "repeat_cycles_per_load"]
all_rows = [np.genfromtxt(path, delimiter=",", names=True)
            for path in sorted(root.glob("p0_seed*.csv"))]
raw = np.concatenate(all_rows)
valid = raw[raw["valid"] == 1]
warm = valid[valid["ref_sm"] >= 0]
ids = np.unique(valid["target_sm"]).astype(int)
id_to_index = {value: i for i, value in enumerate(ids)}
seeds = np.unique(warm["seed"]).astype(int)


def median_by_sm(rows):
    return np.array([np.median(rows[rows["target_sm"] == sm][names[0]]) for sm in ids])


def split_latency(points):
    ordered = np.sort(points)
    gaps = np.diff(ordered)
    cut = np.argmax(gaps)
    threshold = (ordered[cut] + ordered[cut + 1]) / 2
    return points < threshold, float(gaps[cut])


group = None
home_by_chain = {}
minimum_gap = float("inf")
agree = 0
checks = 0
with (root / "p0_reference_latency.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["seed", "chain", "home_group", "ref_sm", "target_sm",
                     "target_group", *names])
    for seed in seeds:
        for chain in np.unique(warm["chain"]).astype(int):
            rows = warm[(warm["seed"] == seed) & (warm["chain"] == chain)]
            fast, gap = split_latency(median_by_sm(rows))
            minimum_gap = min(minimum_gap, gap)
            if group is None:
                # Anchor group 0 to the SM group containing the smallest observed id.
                group = np.where(fast == fast[0], 0, 1)
            anchor = np.where(fast == fast[0], 0, 1)
            if not np.array_equal(anchor, group):
                raise RuntimeError(f"Inconsistent split for seed {seed}, chain {chain}")
            home = int(group[fast][0])
            home_by_chain[seed, chain] = home
            for ref in np.unique(rows["ref_sm"]).astype(int):
                panel = rows[rows["ref_sm"] == ref]
                votes, _ = split_latency(median_by_sm(panel))
                agree += int(np.array_equal(fast, votes))
                checks += 1
                for i, sm in enumerate(ids):
                    observations = panel[panel["target_sm"] == sm]
                    writer.writerow([seed, chain, home, ref, sm, group[i],
                                     *[round(float(np.median(observations[n])), 4) for n in names]])

with (root / "p0_sm_map.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["smid", "inferred_l2_group"])
    writer.writerows(zip(ids, group))

target_group = np.array([group[id_to_index[int(sm)]] for sm in valid["target_sm"]])
ref_group = np.array([-1 if sm < 0 else group[id_to_index[int(sm)]] for sm in valid["ref_sm"]])
home = np.array([home_by_chain[int(seed), int(chain)]
                 for seed, chain in zip(valid["seed"], valid["chain"])])

categories = [
    ("Warm home SM; local reader", (ref_group == home) & (target_group == home)),
    ("Warm home SM; remote reader", (ref_group == home) & (target_group != home)),
    ("Warm remote SM; home reader", (ref_group >= 0) & (ref_group != home) & (target_group == home)),
    ("Warm remote SM; remote reader", (ref_group >= 0) & (ref_group != home) & (target_group != home)),
    ("Cold; home reader", (ref_group < 0) & (target_group == home)),
    ("Cold; remote reader", (ref_group < 0) & (target_group != home)),
]
with (root / "p0_case_summary.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["case", "samples", "phase", "p10", "median", "p90"])
    for label, mask in categories:
        for phase in names:
            writer.writerow([label, mask.sum(), phase,
                             *np.quantile(valid[phase][mask], [.1, .5, .9]).round(3)])
        print(label, mask.sum(), [round(float(np.median(valid[n][mask])), 2) for n in names])

print(f"Valid {len(valid)}/{len(raw)}. Group sizes: {np.bincount(group).tolist()}. "
      f"Reference/chain split agreement: {agree}/{checks}. "
      f"Minimum gap between warm mode clusters: {minimum_gap:.2f} cycles.")
for seed in seeds:
    print(seed, "address home groups:", [home_by_chain[seed, i] for i in range(8)])

plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(12, 7.6), layout="constrained")
grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
seed = 20261204 if 20261204 in seeds else seeds[-1]
band = [np.where(group == i)[0] for i in range(2)]
order = np.concatenate(band)
top = []
for h in range(2):
    ax = fig.add_subplot(grid[0, h])
    top.append(ax)
    selected = warm[(warm["seed"] == seed) &
                    np.isin(warm["chain"], [c for s, c in home_by_chain
                                           if s == seed and home_by_chain[s, c] == h])]
    refs = np.unique(selected["ref_sm"]).astype(int)
    values = np.array([median_by_sm(selected[selected["ref_sm"] == ref]) for ref in refs])
    heat = ax.imshow(values[:, order], aspect="auto", cmap="viridis", vmin=190, vmax=390)
    ax.axvline(len(band[0]) - .5, color="white", lw=1.6, ls="--")
    ax.set_title(f"Addresses inferred home in group {h}")
    ax.grid(False)
    ax.set_yticks(np.arange(len(refs)), refs)
    ax.set_ylabel("Reference / warming SM")
    centers = [(len(band[0]) - 1) / 2, len(band[0]) + (len(band[1]) - 1) / 2]
    ax.set_xticks(centers, [f"Reader group 0 ({len(band[0])} SMs)",
                            f"Reader group 1 ({len(band[1])} SMs)"])
fig.colorbar(heat, ax=top, label="First traversal (cycles / dependent load)", shrink=.86)

ax = fig.add_subplot(grid[1, :])
for i, (label, mask) in enumerate(categories[:4]):
    values = [valid[phase][mask] for phase in names]
    medians = np.array([np.median(x) for x in values])
    ax.plot(np.arange(3), medians, marker=["o", "s", "^", "D"][i], lw=2,
            ls=["-", "-", "--", "--"][i], label=label)
ax.set_xticks(range(3), ["First traversal", "Second traversal", "Later four traversals"])
ax.set_ylabel("Median cycles / dependent load")
ax.set_ylim(185, 415)
ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=True)
fig.suptitle("A100 L2 locality · 108 observed SM IDs", fontsize=19, fontweight="bold")
fig.savefig(root / "p0_latency.png", dpi=185)
