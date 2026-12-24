"""Fig. 5: selection versus finding tumor, with the arms named in words.

It plots the tables of `tab_tumor.py` (`cells.tsv`, `contrasts.tsv` and `eagle.tsv`) with the
functions of that script, and calculates nothing else. The arms are rows with their names, not the
codes A1 to A7 on an axis.
a: the mean of Δ over the tasks of each family for each arm at e*_t, at 32, 128 and 512 tiles.
b: the paired contrasts pooled over the tumor-intrinsic tasks, with the 95 % interval.
c: EAGLE (25 tiles) minus the exhaustive Virchow2 pipeline with the 95 % interval.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_tumor.py --contrasts $W/analysis/v1/contrasts/contrasts.tsv \\
        --eagle $W/analysis/v1/eagle_pooled/eagle.tsv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from aim1.config import load_config
from aim1.provenance import write_provenance

from tab_tumor import FAMILIES, eagle_family_rows, family_means  # noqa: E402

OUT = Path(__file__).resolve().parent
BLUES = ["#86b6ef", "#2a78d6", "#104281"]   # ordinal: more tiles, darker (as in fig_lesion.py)
ARM_NAMES = {"A1": "Uniform random", "A2": "Spatially stratified", "A3": "Cluster sampling",
             "A4": "Random within tumor", "A5": "CHIEF attention", "A6": "Attention oracle", "A7": "CARE regions"}
FAMILY_NAMES = {"morphology": "Ductal vs lobular", "tumor": "Tumor-intrinsic tasks (mean of 8)",
                "focal": "Lymph-node metastasis (mean of 2)"}
CONTRASTS = [("A5", "A1"), ("A5", "A4"), ("A7", "A4"), ("A6", "A4")]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#d8e6f8"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cfg = load_config()
parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
parser.add_argument("--contrasts", required=True, help="contrasts.tsv of aim1.analysis.contrasts")
parser.add_argument("--eagle", required=True, help="eagle.tsv of aim1.analysis.eagle_pooled")
parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
args = parser.parse_args()
cells, e_star, contrasts, eagle = (pd.read_csv(p, sep="\t") for p in (args.cells, args.e_star, args.contrasts, args.eagle))
eagle_by_family = eagle_family_rows(eagle)
budgets = list(cfg["analysis"]["contrasts"]["budgets"])
means = family_means(cells, e_star, budgets)
pooled = contrasts[contrasts["task"] == "pooled"].set_index(["contrast", "budget"])
margin = float(cells["margin"].iloc[0])
arms = list(ARM_NAMES)
offsets = [-0.24, 0, 0.24]

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig = plt.figure(figsize=(180 / 25.4, 4.6))
top = fig.add_gridspec(1, 3, left=0.17, right=0.985, top=0.93, bottom=0.575, wspace=0.12)
for k, family in enumerate(FAMILIES):
    ax = fig.add_subplot(top[0, k])
    style(ax)
    ax.axvspan(-margin, margin, color=BAND, lw=0, zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=2)
    for color, b, dy in zip(BLUES, budgets, offsets):
        ax.plot([means.loc[(a, b), family] for a in arms], [i + dy for i in range(len(arms))], "o", ms=3.6, mfc=color,
                mec="white", mew=0.6, zorder=4)
    ax.set_ylim(len(arms) - 0.5, -0.5)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([ARM_NAMES[a] for a in arms] if k == 0 else [])
    if k:
        ax.tick_params(axis="y", length=0)
    if family != "focal":
        ax.set_xlim(-0.024, 0.024)
        ax.set_xticks([-0.02, 0, 0.02])
    ax.set_xlabel("Mean Δ (arm minus exhaustive)")
    if k == 0:
        ax.text(-0.52, 1.05, "a", transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.05, FAMILY_NAMES[family], transform=ax.transAxes, fontsize=6.6, color=INK, va="bottom")

bottom = fig.add_gridspec(1, 2, left=0.285, right=0.985, top=0.44, bottom=0.165, wspace=0.62, width_ratios=[1.45, 1])
bx = fig.add_subplot(bottom[0, 0])
style(bx)
bx.axvline(0, color=AXIS, lw=0.8, zorder=2)
for j, (a, b) in enumerate(CONTRASTS):
    for color, bud, dy in zip(BLUES, budgets, offsets):
        r = pooled.loc[(f"{a}-{b}", bud)]
        bx.errorbar(r["diff"], j + dy, xerr=[[r["diff"] - r["diff_low"]], [r["diff_high"] - r["diff"]]], fmt="o", ms=3.6,
                    mfc=color, mec="white", mew=0.6, ecolor=color, elinewidth=0.9, capsize=0, zorder=4)
bx.set_ylim(len(CONTRASTS) - 0.5, -0.5)
bx.set_yticks(range(len(CONTRASTS)))
bx.set_yticklabels([f"{ARM_NAMES[a]} minus\n{ARM_NAMES[b].lower()}" for a, b in CONTRASTS])
bx.set_xlabel("Difference in AUROC, mean of the tumor-intrinsic tasks (95% interval)")
bx.text(-0.66, 1.06, "b", transform=bx.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
bx.text(0, 1.06, "Paired contrasts on the tumor-intrinsic tasks", transform=bx.transAxes, fontsize=6.6, color=INK, va="bottom")

fx = fig.add_subplot(bottom[0, 1])
style(fx)
fx.axvspan(-margin, margin, color=BAND, lw=0, zorder=1)
fx.axvline(0, color=AXIS, lw=0.8, zorder=2)
for j, f in enumerate(FAMILIES):
    r = eagle_by_family[f]
    fx.errorbar(r["diff"], j, xerr=[[r["diff"] - r["diff_low"]], [r["diff_high"] - r["diff"]]], fmt="o", ms=3.6,
                mfc=INK2, mec="white", mew=0.6, ecolor=INK2, elinewidth=0.9, capsize=0, zorder=4)
fx.set_ylim(len(FAMILIES) - 0.5, -0.5)
fx.set_yticks(range(len(FAMILIES)))
fx.set_yticklabels(["Ductal vs lobular", "Tumor-intrinsic", "Lymph-node\nmetastasis"])
fx.set_xlabel("Difference in AUROC (95% interval)")
fx.text(-0.5, 1.06, "c", transform=fx.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
fx.text(0, 1.06, "EAGLE minus exhaustive Virchow2", transform=fx.transAxes, fontsize=6.6, color=INK, va="bottom")

fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.6, mfc=c, mec="white", label=f"{b[1:]} tiles")
                    for c, b in zip(BLUES, budgets)] + [plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label=f"Margin (±{margin:g})")],
           loc="lower center", ncol=4, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_tumor.{ext}", dpi=300)
write_provenance(OUT / "fig_tumor.pdf", inputs=[args.cells, args.e_star, args.contrasts, args.eagle], config_path=cfg.path,
                 extra={"step": "tumor_selection"})
print("wrote", OUT / "fig_tumor.pdf")
