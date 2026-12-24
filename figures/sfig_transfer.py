"""Supplementary Fig. 2: transfer across sites and to biopsies.

Panel a: Δ of a random 10 % of tiles (A1 minus A0, encoder e*_t) in each of the five held-out TCGA-BRCA site folds for
each tissue-wide classification task, with the pooled out-of-fold Δ of the primary table. The fold values are
`fold_delta.tsv` of `aim1.analysis.fold_delta`; the pooled values are `primary_table.tsv` of `aim1.analysis.primary`.
The script checks that the mean of the fold values is `delta_pf` of the primary table.
Panel b: the mean of Δ (A1 minus A0, encoder e*_t) over the tasks that BCNB scores, for BCNB biopsies (95 % interval) and for
the same tasks on TCGA-BRCA resections, against the fraction budget and against the count budget. The values are
`external_curves.tsv` of `aim1.analysis.external_curves`. The script calculates nothing else.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_transfer.py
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
BLUE, RED, BAND = "#2a78d6", "#d03a2f", "#d8e6f8"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
NAMES = {"T1": "T1 Ductal vs lobular", "T2": "T2 ER status", "T3": "T3 PR status", "T4": "T4 HER2 status",
         "T5": "T5 PAM50 subtype", "T6": "T6 TP53 mutation", "T7": "T7 PIK3CA mutation", "T8": "T8 CDH1 mutation",
         "T9": "T9 HRD high", "T10": "T10 Leukocyte fraction", "T11": "T11 Nodal status"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


cfg = load_config()
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--fold-delta", default=str(cfg.output("analysis") / "fold_delta" / "fold_delta.tsv"))
parser.add_argument("--primary", default=str(cfg.output("analysis") / "primary" / "primary_table.tsv"))
parser.add_argument("--external-curves", default=str(cfg.output("analysis") / "external_curves" / "external_curves.tsv"))
parser.add_argument("--no-fold-intervals", action="store_true", help="draw the fold values without their intervals")
parser.add_argument("--out-dir", default=str(OUT), help="where to write the figure (default: this folder)")
args = parser.parse_args()
OUT = Path(args.out_dir)
folds = pd.read_csv(args.fold_delta, sep="\t")
primary = pd.read_csv(args.primary, sep="\t").set_index("task")
tasks = [t for t in NAMES if t in set(folds["task"])]
margin = float(folds["margin"].iloc[0])
for t in tasks:
    mean = folds.loc[folds["task"] == t, "delta"].mean()
    if abs(mean - primary.loc[t, "delta_pf"]) > 1e-7:
        raise ValueError(f"{t}: the mean of the fold values {mean:.6f} differs from delta_pf {primary.loc[t, 'delta_pf']:.6f}")
n_folds = int(folds["fold"].nunique())
curves = pd.read_csv(args.external_curves, sep="\t")
curves = curves[curves["task"] == "mean"]
n_tasks = int(pd.read_csv(args.external_curves, sep="\t").query("cohort == 'bcnb' and task != 'mean'")["task"].nunique())

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig = plt.figure(figsize=(180 / 25.4, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[5.0, 2.1], left=0.2, right=0.985, top=0.955, bottom=0.07, hspace=0.42,
                      wspace=0.3)
ax = fig.add_subplot(gs[0, :])
style(ax)
slot = 0.11                                   # vertical step between the rows of one task
band = (n_folds + 1) * slot + 0.35            # one task: the pooled row, the folds, and a gap
centers = []
for i, t in enumerate(tasks):
    top = -i * band
    p = primary.loc[t]
    ax.plot([p["delta_low"], p["delta_high"]], [top, top], color=INK, lw=1.1, solid_capstyle="butt", zorder=3)
    ax.plot(p["delta"], top, marker="D", ms=3.6, color=INK, mec="white", mew=0.4, zorder=4)
    for k, r in enumerate(folds[folds["task"] == t].sort_values("fold").itertuples()):
        y = top - (k + 1) * slot
        color = BLUE if r.ni else RED
        if not args.no_fold_intervals:
            ax.plot([r.delta_low, r.delta_high], [y, y], color=color, lw=0.8, alpha=0.7, solid_capstyle="butt", zorder=2)
        ax.plot(r.delta, y, marker="o", ms=3.0, color=color, mec=color, mew=0.8, zorder=3)
    centers.append(top - (n_folds + 1) * slot / 2 + slot / 2)
    if i:
        ax.axhline(top + 0.5 * (band - (n_folds + 1) * slot) + slot * 0.5 + 0.02, color=GRID, lw=0.4, zorder=1)
ax.axvspan(-margin, margin, color=BAND, lw=0, zorder=1)
ax.axvline(0, color=AXIS, lw=0.6, zorder=1)
ax.set_yticks(centers)
ax.set_yticklabels([NAMES[t] for t in tasks])
ax.tick_params(axis="y", length=0)
ax.set_ylim(-(len(tasks) - 1) * band - (n_folds + 1) * slot - 0.15, 0.2)
ax.set_xlim(-0.07, 0.085)
ax.set_xlabel("Δ (A1 minus A0), 95% interval")
ax.legend(handles=[Line2D([], [], ls="-", marker="D", ms=3.6, color=INK, mec="white", mew=0.4, label="Pooled out-of-fold, all five folds"),
                    Line2D([], [], ls="-", marker="o", ms=3.0, color=BLUE, label="One site fold, lower bound above -0.02"),
                    Line2D([], [], ls="-", marker="o", ms=3.0, color=RED, label="One site fold, lower bound at or below -0.02"),
                    plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label=f"Margin (±{margin:g})")],
           frameon=False, fontsize=6.2, loc="upper center", ncol=2, handletextpad=0.5, labelspacing=0.4,
           columnspacing=2.0, bbox_to_anchor=(0.5, -0.075))
ax.text(0, 1.03, "a", transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
ax.text(0.025, 1.03, f"Δ of a random 10% of tiles in each of {n_folds} held-out site folds", transform=ax.transAxes,
        fontsize=6.4, color=INK, va="bottom")
# Panel b: BCNB biopsies and TCGA-BRCA resections against budget, as the mean of Δ over the BCNB tasks.
COHORTS = {"bcnb": ("BCNB biopsies", BLUE), "tcga_brca": ("TCGA-BRCA resections", INK)}
bxs = []
for k, (cell, kind, xlabel) in enumerate(zip([gs[1, 0], gs[1, 1]], ["fraction", "count"],
                                                ["Fraction of tiles", "Tiles per slide, b"])):
    bx = fig.add_subplot(cell, sharey=bxs[0] if bxs else None)
    bxs.append(bx)
    style(bx)
    bx.grid(axis="y", color=GRID, lw=0.5)
    bx.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
    bx.axhline(0, color=AXIS, lw=0.6, zorder=1)
    for cohort, (label, color) in COHORTS.items():
        c = curves[(curves["cohort"] == cohort) & (curves["kind"] == kind)].sort_values("value")
        if cohort == "bcnb":
            bx.vlines(c["value"], c["delta_low"], c["delta_high"], color=color, lw=0.9, zorder=3)
        bx.plot(c["value"], c["delta"], marker="o" if cohort == "bcnb" else "D", ms=3.2 if cohort == "bcnb" else 2.8,
                color=color, mec="white", mew=0.4, lw=0.8, zorder=4, label=label)
    bx.set_xscale("log")
    values = sorted(curves.loc[curves["kind"] == kind, "value"].unique())
    bx.set_xticks(values)
    bx.set_xticklabels([f"{v:g}" if kind == "count" else f"{v:.0%}".replace(".0", "") for v in values])
    bx.minorticks_off()
    bx.set_xlabel(xlabel)
    bx.set_ylabel("Δ (A1 minus A0)")
    if k == 0:
        bx.text(0.0, 1.06, "b", transform=bx.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
        bx.text(0.09, 1.06, f"Δ of uniform random selection against budget (mean over {n_tasks} tasks)",
                transform=bx.transAxes, fontsize=6.4, color=INK, va="bottom")
        bx.legend(frameon=False, fontsize=6.2, loc="lower right", handletextpad=0.5, labelspacing=0.4)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sfig_transfer.{ext}", dpi=300)
write_provenance(OUT / "sfig_transfer.pdf", inputs=[args.fold_delta, args.primary, args.external_curves],
                 config_path=cfg.path, extra={"step": "site_transfer", "panels": "a and b"})
print(f"{len(tasks)} tasks, {n_folds} folds; wrote", OUT / "sfig_transfer.pdf")
