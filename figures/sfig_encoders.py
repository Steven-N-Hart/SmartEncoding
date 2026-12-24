"""Supplementary Fig. 7: Δ of uniform random selection against the tile count.

It plots `cells.tsv` (`aim1.analysis.cells`) and calculates nothing else. A1 in the primary regime at
each count budget (`budgets.counts`), for every encoder of the tasks in a panel. A point is the mean of Δ
over the tasks of the panel, against the mean of their median tile counts. Panels a to d are the task
groups of GROUPS. The shaded band is the margin. Panel e is retrieval (R1 and R2, `retrieval_cells.tsv` of
`aim1.analysis.retrieval_cells`, no regime). Panel f is `tertiles.tsv` (`aim1.analysis.tertiles`): A1 at the
fraction budgets, the mean of Δ over the tissue-wide tasks T1 to T11 at e*_t, one line for each tertile of N
(small, medium, large).

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_encoders.py
(`--cells`, `--retrieval` (one or more tables) and `--tertiles` give other inputs.)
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

OUT = Path(__file__).resolve().parent
GROUPS = [("Morphology and receptor status (T1–T4)", ["T1", "T2", "T3", "T4"]),
          ("Expression and mutation (T5–T8)", ["T5", "T6", "T7", "T8"]),
          ("Genomic, immune and staging (T9–T11)", ["T9", "T10", "T11"]),
          ("Focal detection (F1, F2)", ["F1", "F2"])]
ENCODERS = [("virchow2", "Virchow2", "-", "o"), ("uni_v2", "UNI2-h", "--", "s"), ("gigapath", "Prov-GigaPath", "-.", "^"),
            ("gigapath-flash", "GigaPath-Flash", ":", "v"), ("conch_v15", "CONCH v1.5", (0, (5, 1, 1, 1, 1, 1)), "D"),
            ("ctranspath", "CTransPath-CHIEF", (0, (1, 1)), "P")]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, BAND = "#2a78d6", "#d8e6f8"
TERTILE_BLUES = ["#86b6ef", "#2a78d6", "#104281"]   # ordinal: larger slides, darker (as in fig_tumor.py)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def curve(cells: pd.DataFrame, tasks, encoder: str, counts, regime="primary") -> pd.DataFrame:
    """Mean Δ and mean median tile count of the tasks at each count budget; none if a task lacks the encoder."""
    mine = cells[(cells["arm"] == "A1") & (cells["regime"] == regime) & (cells["encoder"] == encoder)
                 & cells["task"].isin(tasks) & cells["budget"].isin(counts)]
    if mine["task"].nunique() != len(tasks):
        return None
    return mine.groupby("budget")[["delta", "median_tiles"]].mean().loc[counts]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cfg = load_config()
parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
parser.add_argument("--retrieval", nargs="+", default=[str(cfg.output("analysis") / "retrieval_cells" / "retrieval_cells.tsv")])
parser.add_argument("--tertiles", default=str(cfg.output("analysis") / "tertiles" / "tertiles.tsv"))
args = parser.parse_args()
tertiles = pd.read_csv(args.tertiles, sep="\t")
cells = pd.read_csv(args.cells, sep="\t")
retrieval = pd.concat([pd.read_csv(p, sep="\t") for p in args.retrieval])
counts = [f"c{int(b)}" for b in cfg["budgets"]["counts"]]
margin = float(cells["margin"].iloc[0])

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 4.3))
fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.2, wspace=0.34, hspace=0.62)
used = set()
for ax, (title, tasks), letter in zip(axes.flat, GROUPS, "abcd"):
    style(ax)
    ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
    ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
    for key, name, line, marker in ENCODERS:
        d = curve(cells, tasks, key, counts)
        if d is None:   # an encoder that a task of the panel does not have (CAMELYON: five encoders)
            continue
        used.add(key)
        ax.plot(d["median_tiles"], d["delta"], color=BLUE, ls=line, marker=marker, ms=2.8, lw=1.0, mec="white",
                mew=0.4, zorder=4)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([16, 64, 256, 1024]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["16", "64", "256", "1,024"])
    ax.set_xlabel("Tiles per slide, b")
    ax.set_ylabel("Δ (A1 minus A0)")
    ax.text(0, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
    ax.text(0.09, 1.06, title, transform=ax.transAxes, fontsize=6.4, color=INK, va="bottom")
ax = axes[1, 1]
style(ax)
ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
for key, name, line, marker in ENCODERS:
    d = curve(retrieval, ["R1", "R2"], key, counts, regime="none")
    used.add(key)
    ax.plot(d["median_tiles"], d["delta"], color=BLUE, ls=line, marker=marker, ms=2.8, lw=1.0, mec="white", mew=0.4, zorder=4)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([16, 64, 256, 1024]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["16", "64", "256", "1,024"])
ax.set_xlabel("Tiles per slide, b")
ax.set_ylabel("Δ (A1 minus A0)")
ax.text(0, 1.06, "e", transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
ax.text(0.09, 1.06, "Retrieval (R1, R2)", transform=ax.transAxes, fontsize=6.4, color=INK, va="bottom")
ax = axes[1, 2]
style(ax)
ax.axhspan(-margin, margin, color=BAND, lw=0, zorder=1)
ax.axhline(0, color=AXIS, lw=0.6, zorder=2)
fractions = [f"f{float(f):.4f}" for f in cfg["budgets"]["fractions"]]
mean = tertiles.groupby(["tertile", "budget"])["delta"].mean()
for tertile, color, label in zip(["small", "medium", "large"], TERTILE_BLUES, ["Small", "Medium", "Large"]):
    ax.plot([float(b[1:]) * 100 for b in fractions], mean.loc[tertile].loc[fractions], color=color, marker="o", ms=2.8,
            lw=1.0, mec="white", mew=0.4, zorder=4, label=label)
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_xlabel("Tiles per slide, % of N")
ax.set_ylabel("Δ (A1 minus A0)")
ax.text(0, 1.06, "f", transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
ax.text(0.09, 1.06, "Tissue-wide tasks by slide size", transform=ax.transAxes, fontsize=6.4, color=INK, va="bottom")
ax.legend(title="Slide size (N)", loc="lower right", frameon=False, fontsize=6, title_fontsize=6, handlelength=1.6)
handles = [Line2D([], [], color=BLUE, ls=line, marker=marker, ms=2.8, lw=1.0, mec="white", mew=0.4, label=name)
           for key, name, line, marker in ENCODERS if key in used]
handles.append(plt.Rectangle((0, 0), 1, 1, fc=BAND, ec="none", label=f"Margin (±{margin:g})"))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.2, handlelength=2.2,
           columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sfig_encoders.{ext}", dpi=300)
write_provenance(OUT / "sfig_encoders.pdf", inputs=[args.cells, *args.retrieval, args.tertiles], config_path=cfg.path, extra={"step": "encoder_curves"})
print("wrote", OUT / "sfig_encoders.pdf")
