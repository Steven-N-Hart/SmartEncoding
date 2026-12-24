"""Fig. 3: Δ of uniform random selection against the tiles encoded, one panel for each task.

It plots three tables and calculates nothing else: `cells.tsv` (`aim1.analysis.cells`),
`retrieval_cells.tsv` (`aim1.analysis.retrieval_cells`) and `tertiles.tsv` (`aim1.analysis.tertiles`). The minimum
non-inferior budget in each panel comes from `aim1.analysis.bstar.b_star` on the fraction grid, as in
`tab_bstar.py`.

Each task panel shows uniform random selection (A1, primary regime) at all 13 budgets, against the median
number of tiles encoded per bag. The encoder e*_t has its 95 % interval and a marker for each budget
(circle: a fraction budget; square: a count budget; filled: non-inferior). The other encoders are thin grey
lines, and the name in each panel is e*_t. The last panel shows the mean Δ of the tissue-wide tasks T1 to T11
for each tertile of slide size.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_curves.py
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from aim1.analysis.bstar import b_star
from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parent
TASKS = [("T1", "Ductal vs lobular"), ("T2", "ER status"), ("T3", "PR status"), ("T4", "HER2 status"),
         ("T5", "PAM50 subtype"), ("T6", "TP53 mutation"), ("T7", "PIK3CA mutation"), ("T8", "CDH1 mutation"),
         ("T9", "HRD high"), ("T10", "Leukocyte fraction"), ("T11", "Nodal status"),
         ("R1", "Histotype retrieval"), ("R2", "PAM50 retrieval"),
         ("F1", "Node metastasis"), ("F2", "Micrometastasis or ITC")]
GROUP_LETTER = {"T1": "a", "R1": "b", "F1": "c"}   # tissue-wide classification, retrieval, focal
ENCODER_NAMES = {"virchow2": "Virchow2", "uni_v2": "UNI2-h", "gigapath": "Prov-GigaPath",
                 "gigapath-flash": "GigaPath-Flash", "conch_v15": "CONCH v1.5", "ctranspath": "CTransPath-CHIEF"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, BAND, OTHER = "#2a78d6", "#d8e6f8", "#b3b1a9"
TERTILE_BLUES = ["#86b6ef", "#2a78d6", "#104281"]   # ordinal: larger slides, darker (as in fig_tumor.py)
X_TICKS = [16, 128, 1024, 8192]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def bstar_label(rows: pd.DataFrame, grid) -> str:
    """The minimum non-inferior fraction of the task at e*_t, as Supplementary Table 6 gives it."""
    fractions = rows[rows["budget"].str.startswith("f")]
    b = b_star(fractions.assign(budget_value=fractions["budget"].str[1:].astype(float)), grid)
    if b["b_star"] is None:
        return "Not non-inferior below 100%"
    return f"Non-inferior from {100 * b['b_star']:g}% ({b['b_star_median_tiles']:,.0f} tiles)"


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cfg = load_config()
base = cfg.output("analysis")
parser.add_argument("--cells", default=str(base / "cells" / "cells.tsv"))
parser.add_argument("--retrieval", nargs="+", default=[str(base / "retrieval_cells" / "retrieval_cells.tsv")])
parser.add_argument("--tertiles", default=str(base / "tertiles" / "tertiles.tsv"))
parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
args = parser.parse_args()
cells = pd.read_csv(args.cells, sep="\t")
retrieval = pd.concat([pd.read_csv(p, sep="\t") for p in args.retrieval])
tertiles = pd.read_csv(args.tertiles, sep="\t")
star = dict(pd.read_csv(args.e_star, sep="\t")[["task", "encoder"]].itertuples(index=False))
a1 = pd.concat([cells[(cells["arm"] == "A1") & (cells["regime"] == "primary")], retrieval[retrieval["arm"] == "A1"]])
margin = float(cells["margin"].iloc[0])
grid = cfg["budgets"]["fractions"]
primary = f"f{float(cfg['analysis']['primary']['fraction']):.4f}"   # the budget of the primary endpoint

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2})
fig, axes = plt.subplots(4, 4, figsize=(180 / 25.4, 6.9))
fig.subplots_adjust(left=0.07, right=0.985, top=0.955, bottom=0.125, wspace=0.36, hspace=0.62)
for ax, (task, name) in zip(axes.flat, TASKS):
    style(ax)
    mine = a1[a1["task"] == task]
    focal = task.startswith("F")
    ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
    ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
    for encoder, rows in mine.groupby("encoder"):
        if encoder != star[task]:
            rows = rows.sort_values("median_tiles")
            ax.plot(rows["median_tiles"], rows["delta"], color=OTHER, lw=0.6, zorder=3)
    rows = mine[mine["encoder"] == star[task]].sort_values("median_tiles")
    if len(rows) != 13:
        raise ValueError(f"{task}: expected 13 budgets at e*_t, found {len(rows)}")
    ax.plot(rows["median_tiles"], rows["delta"], color=BLUE, lw=0.9, zorder=4)
    ax.vlines(rows["median_tiles"], rows["delta_low"], rows["delta_high"], color=BLUE, lw=0.7, zorder=4)
    for r in rows.itertuples():
        ax.plot(r.median_tiles, r.delta, marker="o" if r.budget.startswith("f") else "s",
                ms=4.4 if r.budget == primary else 3.0, mfc=BLUE if r.ni else "white",
                mec=INK if r.budget == primary else BLUE, mew=0.8 if r.budget == primary else 0.6, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(11, 14000)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in X_TICKS])
    ax.set_ylim((-0.56, 0.06) if focal else (-0.095, 0.055))
    ax.yaxis.set_major_locator(FixedLocator([-0.4, -0.2, 0] if focal else [-0.08, -0.04, 0, 0.04]))
    letter = GROUP_LETTER.get(task, "")
    ax.text(0, 1.2, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
    ax.text(0.09 if letter else 0, 1.2, name, transform=ax.transAxes, fontsize=6.6, color=INK, va="bottom")
    ax.text(0, 1.05, bstar_label(rows, grid), transform=ax.transAxes, fontsize=5.6, color=MUTED, va="bottom")
    ax.text(0.98, 0.04, ENCODER_NAMES[star[task]], transform=ax.transAxes, fontsize=5.6, color=MUTED, ha="right", va="bottom")
for ax in axes[:, 0]:
    ax.set_ylabel("Δ (random minus exhaustive)")
axes[3, 1].set_ylabel("Δ (focal scale)")
for ax in axes[3, :3]:
    ax.set_xlabel("Median tiles encoded per bag")

ax = axes[3, 3]   # the slide-size panel
style(ax)
ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
fractions = [f"f{float(f):.4f}" for f in grid]
mean = tertiles.groupby(["tertile", "budget"])["delta"].mean()
for tertile, color, label in zip(["small", "medium", "large"], TERTILE_BLUES, ["Small", "Medium", "Large"]):
    ax.plot([float(b[1:]) * 100 for b in fractions], mean.loc[tertile].loc[fractions], color=color, marker="o", ms=2.8,
            lw=1.0, mec="white", mew=0.4, zorder=4, label=label)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_ylim(-0.022, 0.022)
ax.set_xlabel("Tiles encoded, % of the bag")
ax.text(0, 1.2, "d", transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
ax.text(0.09, 1.2, "By slide size", transform=ax.transAxes, fontsize=6.6, color=INK, va="bottom")
ax.text(0, 1.05, "Mean of the tissue-wide tasks T1–T11", transform=ax.transAxes, fontsize=5.6, color=MUTED, va="bottom")
ax.legend(loc="lower right", frameon=False, fontsize=5.8, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)

mark = dict(ls="none", ms=3.2, mec=BLUE, mew=0.6)
handles = [Line2D([], [], marker="o", mfc=BLUE, label="Fraction budget (1% to 50%)", **mark),
           Line2D([], [], marker="s", mfc=BLUE, label="Count budget (16 to 1,024 tiles)", **mark),
           Line2D([], [], marker="o", mfc="white", label="Open marker: not non-inferior", **mark),
           Line2D([], [], marker="o", ls="none", ms=4.4, mfc=BLUE, mec=INK, mew=0.8, label="Primary endpoint (10%)"),
           Line2D([], [], color=BLUE, lw=0.8, label="95% interval"),
           Line2D([], [], color=OTHER, lw=0.8, label="Other encoders"),
           plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label=f"Margin (±{margin:g})")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.2, handlelength=1.6,
           columnspacing=1.6, handletextpad=0.5, bbox_to_anchor=(0.5, 0.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_curves.{ext}", dpi=300)
write_provenance(OUT / "fig_curves.pdf", inputs=[args.cells, *args.retrieval, args.tertiles, args.e_star], config_path=cfg.path,
                 extra={"step": "budget_curves"})
print("wrote", OUT / "fig_curves.pdf")
