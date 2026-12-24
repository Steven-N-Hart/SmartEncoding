"""Supplementary Fig. 6: the tiles that each arm selects.

The 128 tiles (count budget c128, draw 0) that A1, A2, A3, A4, A5 and A7 select on the 10x
grid (G256l, 256-µm tiles) of two slides, read from the bag index store
(`paths.outputs.bags`): a, TCGA-BRCA patient TCGA-A2-A04W, who has one slide; b, CAMELYON16
slide test_001, which has exhaustive contours. A2 shows its cells (one side for the bag,
from the corner of the tile bounding box). A4 shows the tiles that the detector fit of the
bag's split flags (fits.tsv threshold). Panel b shows the lesion outlines (the Tumor
outlines minus the Exclusion outlines) and counts the selected tiles whose center
is in a lesion (the CAMELYON tile labels). The two slides were picked by eye, among slides of
mid size with some tumor, to show the arms clearly. The tiles are the stored selections.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/sfig_selection.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from shapely import union_all

from aim1.annotations.asap import read_asap
from aim1.config import load_config
from aim1.tiling.grid_map import read_coords
from aim1.tiling.qc_overlay import bar_label, nice_bar_um
from aim1.tiling.run_trident import coords_dir_name

OUT = Path(__file__).resolve().parent
cfg = load_config()

GRID, BUDGET, DRAW = "G256l", "c128", 0
EXAMPLES = [("a", "tcga_brca", "TCGA-A2-A04W", "TCGA-BRCA, patient TCGA-A2-A04W (one slide)"),
            ("b", "camelyon16", "test_001", "CAMELYON16, slide test_001 (four lymph-node sections with metastases)")]
ARMS = [("A1", "Uniform random"), ("A2", "Spatial grid"), ("A3", "k-means clusters"),
        ("A4", "Random within tumor"), ("A5", "CHIEF attention"), ("A7", "CARE regions")]
MPP = {20: 0.5, 10: 1.0}  # µm per pixel at each magnification (Methods, Slide processing)
PICK, PICK_EDGE = "#1baf7a", "#0a4f37"  # 256-µm tiles, as in Figs. 1 and 2
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
FLAG_ALPHA, FADE, IMAGE_PX = 0.45, 0.5, 1400  # flagged-tile shade, blend with white, image width
BACKING = {"boxstyle": "round,pad=0.15,rounding_size=0.3", "fc": "white", "ec": "none", "alpha": 0.8}

W_MM, LEFT, RIGHT, GAP = 180, 2.0, 2.0, 1.5
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42})


def lesion_outline(slide: str):
    a = cfg["annotations"]["camelyon"]
    groups = read_asap(Path(cfg["cohorts"]["camelyon16"]["annotation_dir"]) / f"{slide}.xml")
    lesion = union_all(groups.get(a["lesion_group"], []))
    if groups.get(a["exclusion_group"]):
        lesion = lesion.difference(union_all(groups[a["exclusion_group"]]))
    return lesion


def load(cohort: str, bag: str) -> dict:
    store = cfg.output("bags") / cohort
    slides = pd.read_csv(store / "bags.tsv", sep="\t")
    row = slides[slides["bag"] == bag]
    if len(row) != 1:
        raise ValueError(f"{bag} must have one slide, not {len(row)}")
    row = row.iloc[0]
    slide = row["slide"]
    index = pd.read_csv(cfg.output("packed") / cohort / "ctranspath_index.tsv", sep="\t").set_index("slide").loc[slide]
    t, g = cfg["trident"], cfg["trident"]["grids"][GRID]
    xy, side = read_coords(cfg.output("trident") / index["job_dir"] / coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
                           / "patches" / f"{slide}_patches.h5")
    picks = {}
    for arm, _ in ARMS:
        p = pd.read_parquet(store / GRID / arm / f"{BUDGET}.parquet", filters=[("bag", "==", bag), ("draw", "==", DRAW)])
        picks[arm] = p["row"].to_numpy()
        if len(picks[arm]) != 128:
            raise ValueError(f"{bag} {arm}: {len(picks[arm])} tiles, not 128")
    cells = pd.read_csv(store / GRID / "A2" / "cells.tsv", sep="\t")
    cell_side = float(cells.loc[(cells["bag"] == bag) & (cells["budget"] == BUDGET), "cell_side"].item())
    fits = pd.read_csv(cfg.output("detector") / "fits.tsv", sep="\t").set_index("fit")["threshold"]
    scores = np.load(cfg.output("detector") / "scores" / cohort / f"{row['a4_fit']}.npy", mmap_mode="r")
    flagged = np.asarray(scores[index["start"]:index["stop"]]) >= fits[row["a4_fit"]]
    out = {"slide": slide, "xy": xy.astype(float), "side": float(side), "picks": picks, "cell_side": cell_side,
           "flagged": flagged, "um_per_px": g["patch_size"] * MPP[g["mag"]] / side, "lesion": None}
    if cohort.startswith("camelyon"):
        out["lesion"] = lesion_outline(slide)
        labels = pd.read_parquet(cfg.output("annotations") / "camelyon_tile_labels.parquet",
                                 filters=[("slide", "==", slide), ("grid", "==", GRID)])
        out["in_lesion"] = set(labels["tile_index"])
    m = pd.read_csv(cfg.output("manifests") / f"{cohort}.tsv", sep="\t").set_index("slide_id")
    x0, y0 = out["xy"].min(axis=0) - 2 * side
    x1, y1 = out["xy"].max(axis=0) + 3 * side
    s = openslide.OpenSlide(m.loc[slide, "path"])
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, s.dimensions[0]), min(y1, s.dimensions[1])
    level = s.get_best_level_for_downsample((x1 - x0) / IMAGE_PX)
    ds = s.level_downsamples[level]
    image = s.read_region((int(x0), int(y0)), level, (int((x1 - x0) / ds), int((y1 - y0) / ds))).convert("RGB")
    image = image.resize((IMAGE_PX, int(IMAGE_PX * (y1 - y0) / (x1 - x0))))
    out["image"] = (np.asarray(image, dtype=float) * (1 - FADE) + 255 * FADE) / 255
    out["box"] = (x0, y0, x1, y1)
    return out


def tiles(ax, xy, side, **kw):
    ax.add_collection(PatchCollection([Rectangle((x, y), side, side) for x, y in xy], **kw))


def cell_lines(ex: dict) -> list:
    """The A2 cells: from the corner of the tile bounding box, one cell side for the bag."""
    step = ex["cell_side"] * ex["side"]
    lo, hi = ex["xy"].min(axis=0), ex["xy"].max(axis=0) + ex["side"]
    xs = lo[0] + step * np.arange(int(np.ceil((hi[0] - lo[0]) / step)) + 1)
    ys = lo[1] + step * np.arange(int(np.ceil((hi[1] - lo[1]) / step)) + 1)
    return ([[(x, ys[0]), (x, ys[-1])] for x in xs] + [[(xs[0], y), (xs[-1], y)] for y in ys])


def scale_bar(ax, ex: dict) -> None:
    x0, y0, x1, y1 = ex["box"]
    um = nice_bar_um(x1 - x0, ex["um_per_px"], fraction=0.3)
    length = um / ex["um_per_px"]
    bx, by = x0 + 0.05 * (x1 - x0), y1 - 0.07 * (y1 - y0)
    ax.plot([bx, bx + length], [by, by], color=INK, lw=1.2, solid_capstyle="butt", zorder=6)
    ax.text(bx + length / 2, by - 0.03 * (y1 - y0), bar_label(um), fontsize=5, color=INK, ha="center", va="bottom",
            zorder=6, bbox=BACKING)


def panel(ax, ex: dict, arm: str) -> None:
    x0, y0, x1, y1 = ex["box"]
    ax.imshow(ex["image"], extent=(x0, x1, y1, y0), interpolation="lanczos", zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_axis_off()
    side, xy, pick = ex["side"], ex["xy"], ex["picks"][arm]
    if arm == "A4":
        tiles(ax, xy[ex["flagged"]], side, facecolor=INK2, edgecolor="none", alpha=FLAG_ALPHA, zorder=2)
    if arm == "A2":
        ax.add_collection(LineCollection(cell_lines(ex), colors=MUTED, linewidths=0.3, zorder=3))
    if ex["lesion"] is not None:
        for poly in getattr(ex["lesion"], "geoms", [ex["lesion"]]):
            for ring in [poly.exterior, *poly.interiors]:
                x, y = ring.xy
                ax.plot(x, y, color=INK, lw=0.45, zorder=4)
    tiles(ax, xy[pick], side, facecolor=PICK, edgecolor=PICK_EDGE, linewidth=0.3, zorder=5)
    scale_bar(ax, ex)
    notes = []
    if arm == "A4":
        notes.append(f"{int(ex['flagged'].sum()):,} flagged")
    if ex["lesion"] is not None:
        notes.append(f"{len(set(pick) & ex['in_lesion'])} in a lesion")
    if notes:
        ax.text(x1 - 0.03 * (x1 - x0), y1 - 0.04 * (y1 - y0), "\n".join(notes), fontsize=5, color=INK2,
                ha="right", va="bottom", zorder=6, linespacing=1.15, bbox=BACKING)


examples = [(letter, title, load(cohort, bag)) for letter, cohort, bag, title in EXAMPLES]
for _, title, ex in examples:
    n_lesion = len(ex.get("in_lesion", ()))
    print(f"{ex['slide']}: {len(ex['xy']):,} tiles, {int(ex['flagged'].sum()):,} flagged, cell side {ex['cell_side']:.2f} tiles"
          + (f", {n_lesion} lesion tiles" if n_lesion else ""))

panel_w = (W_MM - LEFT - RIGHT - GAP * (len(ARMS) - 1)) / len(ARMS)
heights = [panel_w * (ex["box"][3] - ex["box"][1]) / (ex["box"][2] - ex["box"][0]) for _, _, ex in examples]
TITLE, HEADER, ROW_GAP, LEGEND = 4.0, 4.0, 2.5, 6.0
H_MM = TITLE + sum(HEADER + h for h in heights) + ROW_GAP * (len(examples) - 1) + LEGEND
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))

top = H_MM - TITLE
for r, ((letter, title, ex), h) in enumerate(zip(examples, heights)):
    fig.text(LEFT / W_MM, (top - HEADER / 2) / H_MM, letter, fontsize=8, fontweight="bold", va="center")
    fig.text((LEFT + 3) / W_MM, (top - HEADER / 2) / H_MM, title, fontsize=6.5, color=INK, va="center")
    y = top - HEADER - h
    for c, (arm, name) in enumerate(ARMS):
        x = LEFT + c * (panel_w + GAP)
        ax = fig.add_axes([x / W_MM, y / H_MM, panel_w / W_MM, h / H_MM])
        panel(ax, ex, arm)
        if r == 0:
            fig.text((x + panel_w / 2) / W_MM, (H_MM - TITLE / 2) / H_MM, f"{arm}  {name}", fontsize=6.5,
                     fontweight="bold", color=INK, ha="center", va="center")
    top = y - ROW_GAP

handles = [Rectangle((0, 0), 1, 1, facecolor=PICK, edgecolor=PICK_EDGE, linewidth=0.3),
           Rectangle((0, 0), 1, 1, facecolor=INK2, alpha=FLAG_ALPHA, edgecolor="none"),
           Line2D([], [], color=MUTED, lw=0.6), Line2D([], [], color=INK, lw=0.6)]
fig.legend(handles, ["Selected tile (b = 128, 256 µm)", "Flagged by the tumor detector (A4)", "A2 grid cell",
                     "Lesion outline (b)"], loc="lower center", ncol=4, frameon=False, fontsize=6,
           bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=2.0)

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"sfig_selection.{ext}", dpi=300)
print("wrote", OUT / "sfig_selection.pdf")
