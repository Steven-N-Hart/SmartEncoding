"""Supplementary Fig. 4: Δ against the tile count for every arm.

It plots `cells.tsv` (`aim1.analysis.cells`) and calculates nothing else. For each arm at e*_t, a point is the
mean of Δ over the tasks of a family (morphology T1, tumor-intrinsic T2 to T9, focal F1 and F2) at a count budget
(`budgets.counts`), against the mean of their median tile counts. Row a is the primary regime, row b the secondary
regime (`--secondary`). An arm without cells in a regime is left out and marked "(primary only)" in the legend.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_arms.py --secondary $W/analysis/v1/cells_secondary/cells.tsv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from aim1.config import load_config
from aim1.provenance import write_provenance
from tab_tumor import ARMS, FAMILIES

OUT = Path(__file__).resolve().parent
TITLES = {"morphology": "Morphology (T1)", "tumor": "Tumor-intrinsic (T2–T9)", "focal": "Focal (F1, F2)"}
STYLE = {"A1": ("#898781", "-", "o"), "A2": ("#2a78d6", "--", "s"), "A3": ("#12b5c9", "-.", "^"),
         "A4": ("#d9642b", "-", "v"), "A5": ("#8a5bd0", ":", "D"), "A6": ("#2f9e57", "-", "P"),
         "A7": ("#c23d6e", "--", "X")}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BAND = "#d8e6f8"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def curves(cells: pd.DataFrame, e_star: pd.DataFrame, regime: str, tasks, counts) -> dict:
    """Mean Δ and mean median tile count of the tasks at each count budget, for each arm at e*_t."""
    star = set(zip(e_star["task"], e_star["encoder"]))
    mine = cells[(cells["regime"] == regime) & cells["task"].isin(tasks) & cells["budget"].isin(counts)]
    mine = mine[[(t, e) in star for t, e in zip(mine["task"], mine["encoder"])]]
    out = {}
    for arm, part in mine.groupby("arm"):
        if part.groupby("budget")["task"].nunique().reindex(counts).ne(len(tasks)).any():
            continue
        out[arm] = part.groupby("budget")[["delta", "median_tiles"]].mean().loc[counts]
    return out


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cfg = load_config()
parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
parser.add_argument("--secondary", required=True, help="cells.tsv of the secondary regime")
parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
args = parser.parse_args()
cells = pd.concat([pd.read_csv(args.cells, sep="\t"), pd.read_csv(args.secondary, sep="\t")])
cells = cells.drop_duplicates(["task", "encoder", "aggregator", "arm", "budget", "regime"])
e_star = pd.read_csv(args.e_star, sep="\t")
counts = [f"c{int(b)}" for b in cfg["budgets"]["counts"]]
margin = float(cells["margin"].iloc[0])

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 4.6), sharey="row")
fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.2, wspace=0.12, hspace=0.5)
absent = set()
for r, (regime, letter) in enumerate([("primary", "a"), ("secondary", "b")]):
    for c, (family, tasks) in enumerate(FAMILIES.items()):
        ax = axes[r, c]
        style(ax)
        ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
        ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
        found = curves(cells, e_star, regime, tasks, counts)
        absent |= {a for a in ARMS if a not in found}
        for arm, d in found.items():
            color, line, marker = STYLE[arm]
            ax.plot(d["median_tiles"], d["delta"], color=color, ls=line, marker=marker, ms=2.8, lw=1.0, mec="white",
                    mew=0.4, zorder=4)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([16, 64, 256, 1024]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["16", "64", "256", "1,024"])
        ax.set_xlabel("Tiles per slide, b")
        if c == 0:
            ax.set_ylabel("Δ (arm minus A0)")
            ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
        ax.text(0, 1.06, TITLES[family], transform=ax.transAxes, fontsize=6.4, color=INK, va="bottom")
handles = [Line2D([], [], color=STYLE[a][0], ls=STYLE[a][1], marker=STYLE[a][2], ms=2.8, lw=1.0, mec="white", mew=0.4,
                  label=f"{a} {n}" + (" (primary only)" if a in absent else "")) for a, n in ARMS.items()]
handles.append(plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label=f"Margin (±{margin:g})"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.2, handlelength=2.2,
           columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sfig_arms.{ext}", dpi=300)
write_provenance(OUT / "sfig_arms.pdf", inputs=[args.cells, args.secondary, args.e_star], config_path=cfg.path,
                 extra={"step": "arm_curves"})
print("wrote", OUT / "sfig_arms.pdf", "absent:", sorted(absent))
