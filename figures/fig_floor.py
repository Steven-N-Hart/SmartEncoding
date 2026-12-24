"""Fig. 2: the random-sampling floor.

Also prints the exact values of Supplementary Table 4. The floor
functions are in `aim1.floor` (src/aim1/floor.py).
Count budgets use a slide of N = 8,090 tiles.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_floor.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from aim1.floor import M, k_pmf, p_hit, p_hit_count, phi95

OUT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- inputs
TILES = [  # side (mm), label, encoders, color (categorical slots 1-3)
    (0.112, "112-µm tiles", "Virchow2", "#2a78d6"),
    (0.128, "128-µm tiles", "UNI2-h, Prov-GigaPath, GigaPath-Flash", "#eb6834"),
    (0.256, "256-µm tiles", "CONCH v1.5, CTransPath-CHIEF", "#1baf7a"),
]
BUDGETS = [0.01, 0.05, 0.10, 0.20]
GRAY = {0.01: "#b3b1a9", 0.05: "#83817b", 0.20: "#3f3e3b"}  # ordinal: more budget, darker
LABEL_Y = {0.20: 0.84, 0.10: 0.66, 0.05: 0.48, 0.01: 0.30}  # staggered inline labels
N_TILES = 8090
COUNT_L = [(8, "0.1%", "#b3b1a9"), (32, "0.4%", "#83817b"), (81, "1.0%", "#3f3e3b")]
COUNT_B = [25, 128, 256, 809]

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f1f0eb"

d = np.geomspace(0.08, 4.0, 240)
curves = {}
for s, *_ in TILES:
    pmfs = [k_pmf(x / s) for x in d]
    curves[s] = {phi: np.array([p_hit(p, phi) for p in pmfs]) for phi in BUDGETS}
    curves[s]["phi95"] = np.array([phi95(p) for p in pmfs])

# ---------------------------------------------------------------- Supplementary Table 4
print(f"Supplementary Table 4a ({M * M:,} placements; 1%, 5%, 10%, 20%, phi_0.95, max hit):")
for s, name, *_ in TILES:
    for dd in (0.2, 0.5, 1.0, 2.0):
        pmf = k_pmf(dd / s)
        L = np.pi * (dd / s) ** 2 / 4
        row = " ".join(f"{p_hit(pmf, f):.4f}" for f in BUDGETS)
        print(f"  {s * 1000:.0f} um  d={dd:.1f}  L={L:6.1f}  {row}  {phi95(pmf):.4f}  {1 - pmf[0]:.4f}")
print("Supplementary Table 4b (b = 25, 128, 256, 809):")
for L, lab, _ in COUNT_L:
    print(f"  {lab:5s} L={L:3d}  " + " ".join(f"{p_hit_count(N_TILES, L, b):.4f}" for b in COUNT_B))


def fmt_p(y):
    return ">0.99" if y > 0.99 else f"{y:.2f}"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def size_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.08, 4.0)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 4]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "4"])
    ax.axvspan(0.2, 2.0, color=BAND, lw=0, zorder=0)


def crossing(x, y, level):
    j = np.argmax(y >= level)
    return np.exp(np.interp(level, y[j - 1:j + 1], np.log(x[j - 1:j + 1])))


# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig = plt.figure(figsize=(180 / 25.4, 5.5))  # Nature double-column width
outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.62,
                         left=0.085, right=0.975, top=0.86, bottom=0.085)
top = outer[0].subgridspec(1, 3, wspace=0.12)
bot = outer[1].subgridspec(1, 2, wspace=0.28)
axA = [fig.add_subplot(top[0, j]) for j in range(3)]
axB = fig.add_subplot(bot[0, 0])
axC = fig.add_subplot(bot[0, 1])

# a: hit probability against lesion size, one facet per tile grid
for j, (s, name, enc, col) in enumerate(TILES):
    ax = axA[j]
    style(ax)
    size_axis(ax)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    if j:
        ax.set_yticklabels([])
    for phi in BUDGETS:
        hi = phi == 0.10
        ax.plot(d, curves[s][phi], color=col if hi else GRAY[phi],
                lw=1.9 if hi else 1.0, zorder=4 if hi else 3, solid_capstyle="round")
        h = LABEL_Y[phi]
        ax.text(crossing(d, curves[s][phi], h), h, f"{phi:.0%}", color=INK if hi else INK2,
                fontsize=6.5, fontweight="bold" if hi else "normal",
                ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    for dd in (0.2, 1.0):
        y = p_hit(k_pmf(dd / s), 0.10)
        ax.plot(dd, y, "o", ms=4.2, mfc=col, mec="white", mew=0.9, zorder=7)
        high = y > 0.9
        ax.annotate(fmt_p(y), (dd, y), xytext=(4, -6 if high else 3), textcoords="offset points",
                    ha="left", va="top" if high else "bottom", color=INK, fontsize=6.5, zorder=8)
    ax.text(0.0, 1.13, name, transform=ax.transAxes, color=INK, fontsize=7, fontweight="bold")
    ax.text(0.0, 1.05, enc, transform=ax.transAxes, color=MUTED, fontsize=6.3)
axA[0].set_ylabel("Probability the sample\nincludes the lesion")
axA[1].set_xlabel("Lesion size, d (mm)")
axA[0].text(np.sqrt(0.2 * 2.0), 0.035, "micrometastasis", ha="center", color=MUTED,
            fontsize=6, style="italic")
fig.text(0.012, 0.965, "a", fontsize=8, fontweight="bold", color=INK)
fig.text(0.04, 0.965, "Fraction budget: a random 1, 5, 10 or 20% of the slide's tiles",
         fontsize=7, color=INK)

# b: budget needed for a 0.95 hit probability
style(axB)
size_axis(axB)
axB.set_yscale("log")
axB.set_ylim(0.25, 100)
axB.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100]))
axB.yaxis.set_minor_locator(NullLocator())
axB.set_yticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%", "50%", "100%"])
axB.axhline(10, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=2)
axB.text(0.085, 10 * 1.08, "10% budget", color=INK2, fontsize=6.3, va="bottom")
for s, name, enc, col in TILES:
    y = curves[s]["phi95"] * 100
    axB.plot(d, y, color=col, lw=1.7, zorder=4, solid_capstyle="round")
    first = np.argmax(~np.isnan(y))
    axB.plot(d[first], 100, "o", ms=3.4, mfc="white", mec=col, mew=1.0, zorder=5, clip_on=False)
for (s, name, _, _), lab_d, off in zip(TILES, (1.9, 2.6, 2.2), (-1, 1, 1)):
    yv = np.interp(np.log(lab_d), np.log(d), curves[s]["phi95"] * 100)
    axB.annotate(name.replace("-µm tiles", " µm"), (lab_d, yv),
                 xytext=(3 * off, 3 * off), textcoords="offset points", color=INK2,
                 fontsize=6.3, ha="left" if off > 0 else "right",
                 va="bottom" if off > 0 else "top")
axB.set_xlabel("Lesion size, d (mm)")
axB.set_ylabel("Fraction of tiles needed for\na 0.95 probability of a hit")
axB.text(-0.2, 1.1, "b", transform=axB.transAxes, fontsize=8, fontweight="bold", color=INK)
axB.text(-0.12, 1.1, "Budget needed to include the lesion 95% of the time",
         transform=axB.transAxes, fontsize=7, color=INK)

# c: count budget on an average slide
style(axC)
b = np.unique(np.round(np.geomspace(1, N_TILES, 500)).astype(int))
axC.set_xscale("log")
axC.set_xlim(5, N_TILES)
axC.set_ylim(0, 1.02)
axC.xaxis.set_major_locator(FixedLocator([10, 100, 1000, N_TILES]))
axC.xaxis.set_minor_locator(NullLocator())
axC.set_xticklabels(["10", "100", "1,000", "8,090"])
axC.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
for bb in COUNT_B:
    axC.axvline(bb, color=GRID, lw=0.8, zorder=1)
    axC.text(bb, 1.04, f"{bb}" + (" (10%)" if bb == 809 else ""), color=MUTED, fontsize=6,
             ha="center", va="bottom")
for L, lab, gray in reversed(COUNT_L):
    y = p_hit_count(N_TILES, L, b)
    axC.plot(b, y, color=gray, lw=1.3, zorder=3, solid_capstyle="round",
             label=lab + (" (CAMELYON16\nmedian)" if L == 32 else ""))
leg = axC.legend(title="Lesion share of slide", loc="lower right", frameon=False,
                 fontsize=6.3, title_fontsize=6.3, handlelength=1.6, labelspacing=0.5,
                 borderaxespad=0.2, alignment="left")
for t in leg.get_texts():
    t.set_color(INK2)
leg.get_title().set_color(INK2)
y128 = float(p_hit_count(N_TILES, 32, 128))
axC.plot(128, y128, "o", ms=4.2, mfc=INK, mec="white", mew=0.9, zorder=7)
axC.annotate(f"{y128:.2f}", (128, y128), xytext=(-4, 3), textcoords="offset points",
             ha="right", va="bottom", color=INK, fontsize=6.5)
axC.set_xlabel("Tiles sampled, b (slide of N = 8,090 tiles)")
axC.set_ylabel("Probability the sample\nincludes the lesion")
axC.text(-0.2, 1.1, "c", transform=axC.transAxes, fontsize=8, fontweight="bold", color=INK)
axC.text(-0.12, 1.1, "Count budget: a fixed number of tiles", transform=axC.transAxes,
         fontsize=7, color=INK)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_floor.{ext}", dpi=300)
print("wrote", OUT / "fig_floor.pdf")
