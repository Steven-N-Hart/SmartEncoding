"""Supplementary Fig. 3: decision flips and loss.

It plots `cells.tsv` (`aim1.analysis.cells`) and calculates nothing else except the points of the ROC curve.
a: the flip rate F against Δ for every cell of the table (every task, arm, encoder and budget), coloured by the
task family of `analysis.families`. b: the ROC curve of -F for predicting non-inferiority (`ni`); its area is
the AUROC of `flip_summary.tsv` (`aim1.analysis.flip_summary`), which the script checks.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_flip.py --summary $W/analysis/v1/flip_summary/flip_summary.tsv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parent
FAMILIES = ["morphology", "receptor", "expression", "mutation", "genomic", "immune", "staging", "focal"]
COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#eb6834", "#8a5cd6", "#d6489a", "#12b5c9", "#0b0b0b"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def roc(score: np.ndarray, positive: np.ndarray):
    """False and true positive rates at every threshold of the score, ties together."""
    order = np.argsort(-score, kind="stable")
    score, positive = score[order], positive[order]
    last = np.r_[np.where(np.diff(score))[0], len(score) - 1]
    tp, fp = np.cumsum(positive)[last], np.cumsum(~positive)[last]
    return np.r_[0, fp / (~positive).sum()], np.r_[0, tp / positive.sum()]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cfg = load_config()
parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
parser.add_argument("--summary", required=True, help="flip_summary.tsv of aim1.analysis.flip_summary")
args = parser.parse_args()
cells = pd.read_csv(args.cells, sep="\t")
summary = pd.read_csv(args.summary, sep="\t").set_index("row")
cells["family"] = cells["task"].map(cfg["analysis"]["families"])
ni = cells["ni"].to_numpy(dtype=bool)
fpr, tpr = roc(-cells["flip_rate"].to_numpy(), ni)
area = float(np.trapezoid(tpr, fpr))
if abs(area - float(summary.loc["auroc", "auroc"])) > 1e-3:
    raise ValueError(f"ROC area {area:.4f} differs from flip_summary.tsv {summary.loc['auroc', 'auroc']:.4f}")

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(180 / 25.4, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.2, wspace=0.28)
style(ax)
for family, color in zip(FAMILIES, COLORS):
    d = cells[cells["family"] == family]
    ax.scatter(d["delta"], d["flip_rate"], s=4, color=color, alpha=0.45, lw=0, zorder=3)
margin = float(cells["margin"].iloc[0])
ax.axvline(-margin, color=AXIS, lw=0.8, ls="--", zorder=2)
ax.set_xlabel("Δ (arm minus A0)")
ax.set_ylabel("Flip rate F")
ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.4, color=c, label=f) for f, c in zip(FAMILIES, COLORS)],
          frameon=False, fontsize=6.0, loc="lower left", ncol=2, handletextpad=0.2, labelspacing=0.3, columnspacing=1.0)
style(bx)
bx.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls="--")
bx.plot(fpr, tpr, color=COLORS[0], lw=1.2, zorder=3)
bx.set_xlabel("False-positive rate")
bx.set_ylabel("True-positive rate")
bx.text(0.97, 0.06, f"AUROC {area:.2f}", transform=bx.transAxes, ha="right", color=INK2, fontsize=6.5)
bx.set_aspect("equal")
for a, letter, title in [(ax, "a", f"Flip rate against Δ, {len(cells):,} cells"),
                         (bx, "b", "F predicting non-inferiority")]:
    a.text(0, 1.04, letter, transform=a.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
    a.text(0.07, 1.04, title, transform=a.transAxes, fontsize=6.4, color=INK, va="bottom")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sfig_flip.{ext}", dpi=300)
write_provenance(OUT / "sfig_flip.pdf", inputs=[args.cells, args.summary], config_path=cfg.path, extra={"step": "flip_summary"})
print(f"ROC area {area:.4f}; wrote", OUT / "sfig_flip.pdf")
