"""Fig. 4: lesion size and the sampling floor.

It plots the tables of `aim1.analysis.lesion_hits` and `aim1.analysis.detection` and
calculates nothing else. The grid is the grid of the e*_t of `lesion_detection.task` (F1, Virchow2: G112).

a: for each budget in `analysis.lesion_hits.figure_fractions`, the hit rate of uniform random tiles (A1) of
the slides in each bin of L, the lesion tiles of a slide, with the Wilson interval of the pooled draws
(points); and the exact floor (line), `aim1.floor.p_hit_count`, for a slide with the median N of the grid.
The number above each bin is the number of slides. Slides with no lesion tile have L = 0, a floor of 0 and
no place on a log axis; their number is in the axis label. All positive slides with exhaustive contours.
b: for each arm of `lesion_detection.arms` and size stratum, at `analysis.lesion_hits.table_fraction`, the
hit rate (open) and the detection retention (filled) of the slides that A0 detects (`by_stratum.tsv`),
joined by a line. An arm without predictions is left out and named in the panel.
c: the A1 retention at the same budget in each bin of L, by tertile of N, with the Wilson interval of the
pooled decisions (`by_L_tertile.tsv`).

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_lesion.py --detection $W/analysis/v1/detection
(`--dir` gives another `lesion_hits` directory.)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from aim1 import seeds
from aim1.config import load_config
from aim1.floor import p_hit_count
from aim1.select.budgets import budget_tiles
from aim1.train.datasets import grid_of

OUT = Path(__file__).resolve().parent

BLUES = ["#86b6ef", "#2a78d6", "#104281"]   # ordinal: more budget, darker (as in sfig_power.py)
GREENS = ["#8fd9bb", "#1baf7a", "#0d6b49"]  # ordinal: larger slides, darker
ARM_COLORS = {"A1": "#2a78d6", "A4": "#eb6834", "A5": "#1baf7a", "A7": "#eda100"}   # categorical, fixed order
ARM_NAMES = {"A1": "Uniform random", "A4": "Random within tumor", "A5": "CHIEF attention", "A7": "CARE regions"}
STRATA = [("macro", "Macro\n>2"), ("micro_1-2", "Micro\n1–2"), ("micro_0.5-1", "Micro\n0.5–1"),
          ("micro_0.2-0.5", "Micro\n0.2–0.5"), ("itc", "ITC\n≤0.2")]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def log_l_axis(ax, x_max):
    ax.set_xscale("log")
    ax.set_xlim(0.8, x_max)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1", "10", "100", "1,000"])


def share_axis(ax):
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))


def legend(ax, handles, **kw):
    leg = ax.legend(handles=handles, frameon=False, fontsize=6.0, title_fontsize=6.0, handlelength=1.0,
                    labelspacing=0.35, borderaxespad=0.2, alignment="left", **kw)
    for t in leg.get_texts():
        t.set_color(INK2)
    leg.get_title().set_color(INK2)


parser = argparse.ArgumentParser()
parser.add_argument("--dir", help="default: paths.outputs.analysis/lesion_hits")
parser.add_argument("--detection", required=True, help="the output directory of aim1.analysis.detection")
args = parser.parse_args()
cfg = load_config()
c = cfg["analysis"]["lesion_hits"]
src = Path(args.dir) if args.dir else cfg.output("analysis") / "lesion_hits"
det = Path(args.detection)
e_star = pd.read_csv(cfg.output("a0") / "e_star.tsv", sep="\t").set_index("task")
grid = grid_of(cfg, e_star.loc[cfg["lesion_detection"]["task"], "encoder"])
by_l = pd.read_csv(src / "by_L.tsv", sep="\t")
hits = pd.read_csv(src / "slide_hits.tsv", sep="\t")
by_stratum = pd.read_csv(det / "by_stratum.tsv", sep="\t")
by_tertile = pd.read_csv(det / "by_L_tertile.tsv", sep="\t")
slides = pd.read_csv(det / "slide_detection.tsv", sep="\t")
fractions = list(c["figure_fractions"])
names = [seeds.budget(fraction=f) for f in fractions]
table_budget = seeds.budget(fraction=float(c["table_fraction"]))
mine = hits[(hits["grid"] == grid) & (hits["arm"] == "A1")]
n_med = int(mine["N"].median())
n_zero = int((mine[mine["budget"] == names[0]]["L"] == 0).sum())
bins = by_l[(by_l["grid"] == grid) & (by_l["arm"] == "A1") & (by_l["l_bin"] > 0)]
x_max = 1.5 * bins["median_L"].max()   # room right of the last bin

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig = plt.figure(figsize=(180 / 25.4, 2.85))   # Nature double-column width
cols = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.32, left=0.085, right=0.99, top=0.78, bottom=0.21)

# a: the hit rate and the exact floor
ax = fig.add_subplot(cols[0, 0])
style(ax)
log_l_axis(ax, x_max)
share_axis(ax)
L = np.geomspace(1, x_max, 400)
for color, f, name in zip(BLUES, fractions, names):
    b = int(budget_tiles(n_med, [f])[0])
    ax.plot(L, p_hit_count(n_med, L, b), color=color, lw=1.2, zorder=3, solid_capstyle="round")
    d = by_l[(by_l["grid"] == grid) & (by_l["arm"] == "A1") & (by_l["budget"] == name) & (by_l["l_bin"] > 0)]
    ax.errorbar(d["median_L"], d["hit"], yerr=[d["hit"] - d["hit_low"], d["hit_high"] - d["hit"]], fmt="o", ms=3.4,
                mfc=color, mec="white", mew=0.7, ecolor=color, elinewidth=0.8, capsize=0, zorder=5)
    if f == 0.10:   # the number of slides of each bin, above the axis, once for all budgets
        for x, n in zip(d["median_L"], d["slides"]):
            ax.text(x, 1.03, str(int(n)), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=MUTED, fontsize=5.6, clip_on=False)
legend(ax, [Line2D([], [], color=c_, lw=1.2, marker="o", ms=3.4, mfc=c_, mec="white", mew=0.7, label=f"{f:.0%}")
            for c_, f in zip(BLUES, fractions)], title="Budget", loc="lower right")
ax.set_xlabel(f"Lesion tiles, L ({n_zero} with L = 0 not shown)")
ax.set_ylabel("Lesion hit rate of\nuniform random tiles")
ax.text(0.0, 1.12, "Slides in each bin", transform=ax.transAxes, color=MUTED, fontsize=5.6)

# b: hit and detection retention by arm and stratum
bx = fig.add_subplot(cols[0, 1])
style(bx)
share_axis(bx)
at = by_stratum[by_stratum["budget"] == table_budget].set_index(["size_stratum", "arm"])
arms = [a for a in cfg["lesion_detection"]["arms"] if a in set(at.index.get_level_values("arm"))]
absent = [a for a in cfg["lesion_detection"]["arms"] if a not in arms]
width = 0.62
for k, arm in enumerate(arms):
    dx = (k - (len(arms) - 1) / 2) * width / max(len(arms), 1)
    for i, (code, _) in enumerate(STRATA):
        r = at.loc[(code, arm)]
        bx.plot([i + dx, i + dx], [r["hit"], r["retention"]], color=ARM_COLORS[arm], lw=1.0, alpha=0.55, zorder=3)
        bx.plot(i + dx, r["hit"], "o", ms=3.6, mfc="white", mec=ARM_COLORS[arm], mew=0.9, zorder=5)
        bx.plot(i + dx, r["retention"], "o", ms=3.6, mfc=ARM_COLORS[arm], mec="white", mew=0.7, zorder=6)
for i, (code, _) in enumerate(STRATA):
    bx.text(i, 1.03, str(int(at.loc[(code, "A1"), "slides"])), transform=bx.get_xaxis_transform(), ha="center",
            va="bottom", color=MUTED, fontsize=5.6, clip_on=False)
bx.set_xlim(-0.55, len(STRATA) - 0.45)
bx.set_xticks(range(len(STRATA)))
bx.set_xticklabels([label for _, label in STRATA], fontsize=6.0)
bx.set_xlabel("Largest lesion (mm)")
bx.set_ylabel(f"Share of A0-detected slides, {float(c['table_fraction']):.0%} budget")
handles = [Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=INK2, mew=0.9, label="Hit"),
           Line2D([], [], ls="none", marker="o", ms=3.6, mfc=INK2, mec="white", mew=0.7, label="Detection retention")]
handles += [Line2D([], [], color=ARM_COLORS[a], lw=1.6, label=ARM_NAMES[a]) for a in arms]
legend(bx, handles, loc="lower left")
if absent:
    bx.text(0.98, 0.98, f"{', '.join(absent)}:\nno predictions", transform=bx.transAxes, ha="right",
            va="top", color=MUTED, fontsize=5.6)
bx.text(0.0, 1.12, "A0-detected slides", transform=bx.transAxes, color=MUTED, fontsize=5.6)

# c: A1 retention against L by tertile of N
cx = fig.add_subplot(cols[0, 2])
style(cx)
log_l_axis(cx, x_max)
share_axis(cx)
t = by_tertile[(by_tertile["arm"] == "A1") & (by_tertile["budget"] == table_budget)]
a1 = slides[(slides["arm"] == "A1") & (slides["budget"] == table_budget) & slides["a0_detected"]]
edges = np.quantile(a1["N"], [1 / 3, 2 / 3])
labels = {"small": f"N < {edges[0]:,.0f}", "medium": f"{edges[0]:,.0f} to {edges[1]:,.0f}", "large": f"N > {edges[1]:,.0f}"}
for k, (tertile, color) in enumerate(zip(["small", "medium", "large"], GREENS)):
    d = t[(t["n_tertile"] == tertile) & (t["l_bin"] > 0)].sort_values("median_L")
    x = d["median_L"] * (0.9, 1.0, 1.1)[k]   # a small offset, so that the intervals do not overlap
    cx.errorbar(x, d["retention"], yerr=[d["retention"] - d["retention_low"], d["retention_high"] - d["retention"]],
                fmt="-o", ms=3.0, lw=0.9, color=color, mfc=color, mec="white", mew=0.6, elinewidth=0.7, capsize=0,
                zorder=4 + k, label=labels[tertile])
n0 = int((a1["L"] == 0).sum())
legend(cx, cx.get_legend_handles_labels()[0], title="Tissue tiles, N", loc="lower right")
cx.set_xlabel(f"Lesion tiles, L ({n0} with L = 0 not shown)")
cx.set_ylabel(f"A1 detection retention, {float(c['table_fraction']):.0%} budget")

side_um = int("".join(ch for ch in grid if ch.isdigit()))   # G112 is the 112-µm grid
for axis, letter, title in [(ax, "a", f"Hit rate and exact floor, {side_um}-µm grid, N = {n_med:,}"),
                            (bx, "b", "Hit and detection by arm\nand lesion-size stratum"),
                            (cx, "c", f"A1 retention at {float(c['table_fraction']):.0%} against L,\nby slide-size tertile")]:
    x0 = axis.get_position().x0
    fig.text(x0 - 0.06, 0.985, letter, fontsize=8, fontweight="bold", color=INK, va="top")
    fig.text(x0 - 0.04, 0.985, title, fontsize=6.6, color=INK, va="top")

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_lesion.{ext}", dpi=300)
print(f"{grid}; A0-detected slides {int(a1['slide'].nunique())}; arms {arms}; absent {absent}")
print("wrote", OUT / "fig_lesion.pdf")
