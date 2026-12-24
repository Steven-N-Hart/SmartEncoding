"""Supplementary Fig. 1: power to show non-inferiority.

It plots two tables and calculates nothing else: `power_r.tsv` (`aim1.analysis.power_r`: the measured r and the
A0 inner-validation AUROC of each task) and `power_pairs.tsv` (`aim1.analysis.power`: the
power of each task in each cohort, with the real number of patients and class counts).

a, b: power against the number of test patients for a binary task at a prevalence of 50 % and 20 %.
The AUROC is the median A0 inner-validation AUROC of the binary tasks, and the three lines are the
smallest, the median and the largest r of `power_r.tsv`. Hanley-McNeil standard error for one
AUROC (1982, formulas 1 and 2); paired standard error SE * sqrt(2 (1 - r)) (1983); the seed variance
of the difference (`aim1.analysis.power.seed_variance`, the median of the binary tasks),
scaled from the patients of `power_r.tsv` to n; one-sided alpha of half of `1 - analysis.ci_level`; the
margin `design_choices.ni_margin`; a true difference of zero.
c: the power of each task in each cohort. Dots: the method of `power_pairs.tsv` (Hanley-McNeil for a
binary task, simulation with the paired bootstrap for PAM50). Diamonds: the power from the bootstrap
SE of the difference in `power_r.tsv`, scaled to the number of patients of the cohort.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_power.py
(`--power-r` and `--pairs` give other tables, for a test.)
"""
import argparse
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from aim1.analysis.power import n_needed, power_binary, seed_variance
from aim1.config import load_config

OUT = Path(__file__).resolve().parent

PREVALENCES = [0.50, 0.20]
LINES = ["#86b6ef", "#2a78d6", "#104281"]   # ordinal blue: higher r, darker
TARGET, N_MIN, N_MAX = 0.80, 125, 4000
COHORTS = {"tcga_brca": "TCGA-BRCA, pooled out-of-fold", "bcnb": "BCNB", "cptac_brca": "CPTAC-BRCA", "herohe": "HEROHE"}

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
POINT = "#2a78d6"


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def r_lines(r: pd.Series) -> list[float]:
    """The smallest, the median and the largest r; a line that is within 0.005 of the one before is dropped."""
    out = []
    for value in (r.min(), r.median(), r.max()):
        if not out or value - out[-1] > 0.005:
            out.append(float(value))
    return out


def curve_panel(ax, prev, letter, auc, rs, margin, alpha, n_tcga, seed_var=0.0, n_ref=1.0, xlabel=True):
    style(ax)
    ax.set_xscale("log")
    ax.set_xlim(N_MIN, N_MAX)
    ax.xaxis.set_major_locator(FixedLocator([125, 250, 500, 1000, 2000, 4000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["125", "250", "500", "1,000", "2,000", "4,000"])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1]))
    n = np.geomspace(N_MIN, N_MAX, 400)
    ax.axvline(n_tcga, color=AXIS, lw=0.8, zorder=1)
    ax.text(n_tcga * 1.04, 0.03, f"TCGA-BRCA task\n(about {round(n_tcga, -1):,.0f})", color=MUTED, fontsize=6,
            ha="left", va="bottom")
    ax.axhline(TARGET, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
    colors = LINES[-len(rs):] if len(rs) < 3 else LINES
    points = []
    for r, col in zip(rs, colors):
        ax.plot(n, power_binary(auc, n, prev, r, margin, alpha, seed_var, n_ref), color=col, lw=1.7, zorder=4,
                solid_capstyle="round")
        n80 = n_needed(TARGET, auc, prev, r, margin, alpha, seed_var, n_ref)
        if n80 <= N_MAX:
            ax.plot(n80, TARGET, "o", ms=4.2, mfc=col, mec="white", mew=0.9, zorder=7)
            points.append(n80)
    last = None
    for n80 in sorted(points):
        # A label goes above and to the left of its point; below and to the right if the point before is near.
        below = last is not None and n80 / last < 1.6 and n80 < N_MAX / 2
        ax.annotate(f"{ceil(n80):,}", (n80, TARGET), xytext=(3, -3) if below else (-3, 3), textcoords="offset points",
                    ha="left" if below else "right", va="top" if below else "bottom", color=INK, fontsize=6.5,
                    zorder=8, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        last = n80
    if xlabel:
        ax.set_xlabel("Test patients")
    else:
        ax.tick_params(labelbottom=False)
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, ha="right", va="bottom")
    ax.text(0.02, 1.04, f"Prevalence {prev:.0%}", transform=ax.transAxes, fontsize=7, color=INK, va="bottom")


def pair_panel(ax, pairs, label_x, legend_dx):
    style(ax, grid="x")
    rows, y, ticks, labels, heads = [], 0.0, [], [], []
    for cohort, name in COHORTS.items():
        part = pairs[pairs["cohort"] == cohort].sort_values("task", key=lambda s: s.str.lstrip("TF").astype(int))
        if part.empty:
            continue
        heads.append((y, name))
        y += 1
        for p in part.itertuples():
            rows.append((y, p))
            ticks.append(y)
            labels.append(f"{p.task}   n = {p.n_patients:,}")
            y += 1
        y += 0.4
    for yy, p in rows:
        ax.plot([p.power, p.power_measured_se], [yy, yy], color=AXIS, lw=0.8, zorder=2)
        ax.plot(p.power, yy, "o", ms=4.2, mfc=POINT, mec="white", mew=0.7, zorder=5)
        ax.plot(p.power_measured_se, yy, "D", ms=3.6, mfc="white", mec=INK2, mew=0.8, zorder=4)
    for yy, name in heads:
        ax.text(label_x, yy, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5,
                fontweight="bold", color=INK, zorder=6, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.axvline(TARGET, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(y - 0.4, -0.8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1]))
    ax.set_xlabel("Power to show non-inferiority")
    ax.legend([Line2D([], [], marker="o", color="none", mfc=POINT, mec="white", ms=5),
               Line2D([], [], marker="D", color="none", mfc="white", mec=INK2, ms=4.5)],
              ["Hanley-McNeil, or simulation for PAM50", "From the measured SE of the difference"],
              loc="lower left", bbox_to_anchor=(label_x + legend_dx, 1.0), ncols=1, frameon=False, fontsize=6.3, labelcolor=INK2,
              handletextpad=0.4, columnspacing=1.6, borderaxespad=0.3)
    return len(rows) + len(heads)


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power-r", default=str(cfg.output("analysis") / "power_r" / "power_r.tsv"))
    parser.add_argument("--pairs", default=str(cfg.output("analysis") / "power" / "power_pairs.tsv"))
    parser.add_argument("--out", default=str(OUT), help="the directory of sfig_power.pdf and .png")
    args = parser.parse_args(argv)
    power_r = pd.read_csv(args.power_r, sep="\t")
    pairs = pd.read_csv(args.pairs, sep="\t")
    margin = float(cfg["design_choices"]["ni_margin"])
    alpha = (1 - float(cfg["analysis"]["ci_level"])) / 2
    binary = power_r[power_r["task"].map(lambda t: len(cfg["training"]["tasks"][t]["classes"])) == 2]
    auc, rs = float(binary["m_a0"].median()), r_lines(binary["r"])
    seed_var = float(np.median([seed_variance(cfg, row) for _, row in binary.iterrows()]))
    n_ref = float(binary["n_patients"].median())
    n_tcga = float(pairs[pairs["cohort"] == "tcga_brca"]["n_patients"].median())
    print(f"AUROC {auc:.3f}; r {', '.join(f'{r:.3f}' for r in rs)}; seed SE {np.sqrt(seed_var):.4f} on {n_ref:.0f} "
          f"patients; TCGA-BRCA about {n_tcga:.0f} patients")

    n_rows = len(pairs) + pairs["cohort"].nunique() * 1.4
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.3})
    # Inches. The figure is as wide as the text column of the supplement, so the type prints at its size.
    width, top_in, bottom_in = 372 / 72, 0.72, 0.5
    c_in = 0.105 * n_rows
    gap_in = 0.3                               # between a and b, for the title of b
    ab_in = (c_in - gap_in) / 2
    height = top_in + c_in + bottom_in
    a_left, a_w = 0.42, 1.62                   # the left column: a above b
    col_c, c_left = 2.28, 3.06                 # the right column: c, with room for the cohort names
    c_w = width - 0.08 - c_left
    y_top = height - top_in

    def box(x, y, w, h):
        return [x / width, y / height, w / width, h / height]

    fig = plt.figure(figsize=(width, height))
    ax_a = fig.add_axes(box(a_left, y_top - ab_in, a_w, ab_in))
    ax_b = fig.add_axes(box(a_left, bottom_in, a_w, ab_in))
    ax_c = fig.add_axes(box(c_left, bottom_in, c_w, c_in))
    curve_panel(ax_a, PREVALENCES[0], "a", auc, rs, margin, alpha, n_tcga, seed_var, n_ref, xlabel=False)
    curve_panel(ax_b, PREVALENCES[1], "b", auc, rs, margin, alpha, n_tcga, seed_var, n_ref)
    for ax in (ax_a, ax_b):
        ax.set_ylabel("Power")
    colors = LINES[-len(rs):] if len(rs) < 3 else LINES
    handles = [Line2D([], [], color=c, lw=1.7) for c in colors]
    leg = fig.legend(handles, [f"r = {r:.2f}" for r in rs], ncols=len(rs), loc="lower left",
                     bbox_to_anchor=(a_left / width, (y_top + 0.2) / height), frameon=False, fontsize=6.5,
                     handlelength=1.4, columnspacing=1.0, borderaxespad=0, alignment="left",
                     title=f"Measured r of the paired\nAUROC estimates (AUROC {auc:.2f})", title_fontsize=6.5)
    for t in leg.get_texts():
        t.set_color(INK2)
    leg.get_title().set_color(INK2)
    pair_panel(ax_c, pairs, (col_c - c_left) / c_w, 0.16 / c_w)
    fig.text(col_c / width, (y_top + 0.04) / height, "c", fontsize=8, fontweight="bold", color=INK, va="bottom")
    out = Path(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sfig_power.{ext}", dpi=300)
    print("wrote", out / "sfig_power.pdf")


if __name__ == "__main__":
    main()
