"""Fig. 6: the cost of sparse encoding, in the style of Figs. 2 to 5.

It plots three tables that `timing_displays.py` wrote (`stage_summary.tsv`, `timing_fit.tsv` and
`timing_residuals.tsv`) and calculates nothing else. The pipelines are named in words, each bar has its
total time and speedup, and the ceiling of the fit is drawn.
a: wall-clock time per slide by stage, warm cache (bars: stage medians; diamond, line and label: the median
   total, its interquartile range and the speedup).
b: the speedup over the exhaustive Prov-GigaPath pipeline against the fraction budget, with the fitted
   T(φ) = T_fixed + φ T_var of each encoder, the ceiling T(1) / T_fixed of Prov-GigaPath and the ideal 1/φ.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_cost.py --displays $W/timing/displays/v1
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

from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parent
# Stage colors: categorical slots in a fixed order (as ARM_COLORS in fig_lesion.py). Aggregation takes under
# 0.01 s per slide, so it has no visible bar and no legend entry; the caption says so.
STAGES = [("open_mask_s", "Open slide and mask tissue", "#2a78d6"), ("low_mag_s", "Low-magnification pass", "#eb6834"),
          ("select_s", "Select tiles", "#1baf7a"), ("read_tiles_s", "Read chosen tiles", "#eda100"),
          ("encode_s", "Encode tiles", "#e87ba4")]
PIPELINES = {"a0_gigapath": "Exhaustive (all tiles)", "a1_gigapath_f10": "Uniform random, 10%",
             "a1_gigapath_c128": "Uniform random, 128 tiles", "a4_gigapath_c128": "Random within tumor, 128 tiles",
             "a5_gigapath_c128": "CHIEF attention, 128 tiles", "a7_gigapath_c128": "CARE regions, 128 tiles",
             "a1_flash_f10": "Uniform random, 10%,\nGigaPath-Flash", "eagle": "EAGLE, 25 tiles,\nVirchow2"}
ENCODERS = {"gigapath": ("Prov-GigaPath", "#2a78d6"), "gigapath-flash": ("GigaPath-Flash", "#eb6834")}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"


def style(ax, axis):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK2, width=0.6, length=2.5)
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--displays", required=True, help="the output directory of timing_displays.py")
args = parser.parse_args()
cfg = load_config()
inputs = [Path(args.displays) / name for name in ("stage_summary.tsv", "timing_fit.tsv", "timing_residuals.tsv")]
summary, fits, residuals = (pd.read_csv(p, sep="\t") for p in inputs)
if summary["synthetic"].any() or fits["synthetic"].any() or residuals["synthetic"].any():
    raise ValueError("The timing tables are synthetic test data")
warm = summary[summary["cache_state"] == "warm"].set_index("pipeline").loc[list(PIPELINES)]
d = cfg["analysis"]["distillation"]

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelcolor": INK2,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
fig, (a, b) = plt.subplots(1, 2, figsize=(180 / 25.4, 3.1), gridspec_kw={"width_ratios": [1.5, 1]})
fig.subplots_adjust(left=0.205, right=0.985, top=0.9, bottom=0.25, wspace=0.3)

style(a, "x")
y = np.arange(len(warm))
left = np.zeros(len(warm))
for column, name, color in STAGES:
    a.barh(y, warm[column], left=left, height=0.62, color=color, ec="white", lw=0.6, label=name, zorder=3)
    left += warm[column].to_numpy()
# The stage medians do not add to the median total, so the total has its own marker, interquartile range and label.
a.hlines(y, warm["seconds_q25"], warm["seconds_q75"], color=INK, lw=0.8, zorder=4)
a.plot(warm["seconds"], y, "D", ms=3.2, mfc=INK, mec="white", mew=0.5, zorder=5)
for i, r in enumerate(warm.itertuples()):
    a.text(398, i, f"{r.seconds:.0f} s" + ("" if r.arm == "A0" else f" · {r.speedup:.1f}×"), va="center", ha="right",
           fontsize=6.2, color=INK2)
a.set_yticks(y)
a.set_yticklabels([PIPELINES[p] for p in warm.index])
a.invert_yaxis()
a.set_xlim(0, 400)
a.set_xticks([0, 100, 200, 300])
a.set_xlabel("Seconds per slide")
a.text(-0.4, 1.04, "a", transform=a.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
a.text(0, 1.04, f"Time per slide by stage ({int(warm['n_slides'].iloc[0])} slides)", transform=a.transAxes, fontsize=6.6,
       color=INK, va="bottom")

style(b, "y")
teacher = residuals[residuals["pipeline"] == "A1:" + d["teacher"]].sort_values("budget")
baseline = teacher.loc[teacher["budget"] == 1, "seconds"].item()
x = np.geomspace(teacher["budget"].min(), 1, 200)
b.plot(x, 1 / x, color=MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
b.text(0.14, 12, "Ideal, 1/φ", fontsize=6.2, color=MUTED, ha="left", va="center")
for key in (d["teacher"], d["student"]):
    name, color = ENCODERS[key]
    g = residuals[residuals["pipeline"] == "A1:" + key].sort_values("budget")
    f = fits[fits["pipeline"] == "A1:" + key].iloc[0]
    if not f["holds"] or f["residual_check"] != "yes":
        raise ValueError(f"The timing fit of {key} is not validated")
    b.plot(x, baseline / (f["t_fixed"] + x * f["t_var"]), color=color, lw=1.0, zorder=3)
    b.plot(g["budget"], baseline / g["seconds"], "o", ms=3.6, mfc=color, mec="white", mew=0.6, zorder=4)
ceiling = fits.loc[fits["pipeline"] == "A1:" + d["teacher"], "max_speedup"].item()
b.axhline(ceiling, color=INK2, lw=0.6, ls=(0, (4, 2)), zorder=2)
b.text(1.0, ceiling * 1.1, f"Ceiling of the fit, {ceiling:.2f}×", fontsize=6.2, color=INK2, ha="right", va="bottom")
b.set_xscale("log")
b.set_yscale("log")
b.xaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]))
b.xaxis.set_minor_locator(NullLocator())
b.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
b.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
b.yaxis.set_minor_locator(NullLocator())
b.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×"])
b.set_ylim(0.8, 130)
b.set_xlabel("Tiles encoded, % of the slide")
b.set_ylabel("Speedup over exhaustive Prov-GigaPath")
b.text(-0.2, 1.04, "b", transform=b.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
b.text(0, 1.04, f"Speedup against budget ({int(teacher['n_slides'].iloc[0])} slides)", transform=b.transAxes, fontsize=6.6,
       color=INK, va="bottom")

handles = [plt.Rectangle((0, 0), 1, 1, fc=color, ec="none", label=name) for _, name, color in STAGES]
handles.append(Line2D([], [], color=INK, lw=0.8, marker="D", ms=3.2, mfc=INK, mec="white", mew=0.5, label="Total: median and interquartile range"))
fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=6.2, handlelength=1.2, columnspacing=1.4,
           bbox_to_anchor=(0.2, 0.0))
fig.legend(handles=[Line2D([], [], color=color, lw=1.0, marker="o", ms=3.6, mec="white", mew=0.6, label=name)
                    for name, color in ENCODERS.values()],
           loc="lower right", ncol=1, frameon=False, fontsize=6.2, handlelength=1.8, bbox_to_anchor=(0.985, 0.0))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig_cost.{ext}", dpi=300)
write_provenance(OUT / "fig_cost.pdf", inputs=inputs, config_path=cfg.path, extra={"steps": ["timing_displays", "cost_figure"]})
print("wrote", OUT / "fig_cost.pdf")
