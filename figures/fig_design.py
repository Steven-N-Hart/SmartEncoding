"""Fig. 1: the study design.

A schematic in four panels: a, cohorts and splits; b, processing with Trident;
c, the exhaustive reference and the sparse arms at 13 budgets; d, the endpoints.
The budgets, the tile grids and the Trident release come from configs/aim1.yaml.
The sites and patients of each TCGA-BRCA fold, and the slides of each CAMELYON
center group, come from the fold maps (paths.outputs.splits). The tissue shapes
are drawn, not taken from slides, and the arm icons show the rule of each arm,
not real selections.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/fig_design.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patheffects import withStroke
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

from aim1.config import load_config

OUT = Path(__file__).resolve().parent
cfg = load_config()

# ---------------------------------------------------------------- inputs
SLIDES_TCGA = 1133  # Methods, Cohorts (GDC Data Release 46.0)
EXTERNAL = [("CPTAC-BRCA", "122 tumors"), ("BCNB", "1,058 biopsies"), ("HEROHE", "510 slides")]
MARGIN = 0.02  # Methods, Endpoints
MPP = {20: 0.5, 10: 1.0}  # µm per pixel at each magnification (Methods, Slide processing)
ENCODER_NAMES = {"virchow2": "Virchow2", "uni_v2": "UNI2-h", "gigapath": "Prov-GigaPath",
                 "gigapath-flash": "GigaPath-Flash", "conch_v15": "CONCH v1.5",
                 "ctranspath": "CTransPath-CHIEF"}
TILE_COLOR = {112: "#2a78d6", 128: "#eb6834", 256: "#1baf7a"}  # as in Fig. 2
HATCH = "#eda100"  # categorical slot 4: the arms that save nothing
ARMS = [  # id, name, rule
    ("A1", "Uniform random", "any tissue tile"),
    ("A2", "Spatial grid", "one tile per grid cell"),
    ("A3", "k-means clusters", "in proportion to clusters at low magnification"),
    ("A4", "Random within tumor", "only tiles that the tumor detector flags"),
    ("A5", "CHIEF attention", "the selector of EAGLE, at 10×"),
    ("A6", "Oracle attention", "attention of the exhaustive gated ABMIL model"),
    ("A7", "CARE regions", "tiles of the top-weighted adaptive regions"),
]

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f1f0eb"
CELL, PICK, TISSUE = "#e1e0d9", "#3f3e3b", "#cfcdc5"
ROLE = {"test": ("#52514e", "white"), "validation": ("#c3c2b7", INK), "training": ("white", INK)}

budgets = cfg["budgets"]
grids = cfg["trident"]["grids"]
min_tissue = cfg["trident"]["patching"]["min_tissue_proportion"]
groups = cfg["splits"]["camelyon_groups"]
splits = cfg.output("splits")

with open(splits / "tcga_folds.tsv") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))
fold_sites, fold_patients = defaultdict(set), Counter()
for r in rows:
    fold_sites[int(r["outer_fold"])].add(r["site"])
    fold_patients[int(r["outer_fold"])] += 1
n_folds = cfg["splits"]["tcga_folds"]
assert sorted(fold_sites) == list(range(n_folds))
n_sites = len({r["site"] for r in rows})
with open(splits / "camelyon_folds.tsv") as f:
    group_slides = Counter(r["site"] for r in csv.DictReader(f, delimiter="\t"))
assert set(group_slides) == set(groups)

print(f"TCGA-BRCA: {sum(fold_patients.values()):,} patients, {n_sites} sites")
for k in range(n_folds):
    print(f"  fold {k + 1}: {len(fold_sites[k])} sites, {fold_patients[k]} patients")
print("CAMELYON: " + ", ".join(f"{g} {group_slides[g]}" for g in groups))

# ---------------------------------------------------------------- drawing helpers
W, H = 180, 140  # mm; Nature double-column width
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "hatch.linewidth": 0.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42,  # text stays editable
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
renderer = fig.canvas.get_renderer()


def tint(color, a):
    return tuple(1 - a * (1 - v) for v in to_rgb(color))


def box(x, y, w, h, fc="white", ec=AXIS, lw=0.6, r=0.8, z=1, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, **kw))


def text(x, y, s, size=7, color=INK, weight="normal", ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   zorder=10, linespacing=1.25, **kw)


def run(x, y, parts, gap=1.0, **kw):
    """Texts side by side on one line: parts are (text, size, color, weight)."""
    for s, size, color, weight in parts:
        t = text(x, y, s, size, color, weight, **kw)
        x += t.get_window_extent(renderer).width / fig.dpi * 25.4 + gap
    return x


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), zorder=9,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK2, mutation_scale=5,
                                shrinkA=0, shrinkB=0))


def panel(x, y, letter, title):
    text(x, y, letter, 8, weight="bold")
    text(x + 4, y, title)


def minigrid(x, y, size, n, color, pad=0.12):
    """An n x n grid of tiles; color(i, j) gives the fill of row i (from the bottom), column j."""
    c = size / n
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + j * c + pad, y + i * c + pad), c - 2 * pad, c - 2 * pad,
                                   fc=color(i, j), ec="none", zorder=4))
    return c


def outline(x, y, c, cells, color=INK, lw=0.8):
    """The outer edge of a set of grid cells."""
    for i, j in cells:
        x0, y0 = x + j * c, y + i * c
        for di, dj, seg in ((-1, 0, [(x0, y0), (x0 + c, y0)]), (1, 0, [(x0, y0 + c), (x0 + c, y0 + c)]),
                            (0, -1, [(x0, y0), (x0, y0 + c)]), (0, 1, [(x0 + c, y0), (x0 + c, y0 + c)])):
            if (i + di, j + dj) not in cells:
                ax.plot(*zip(*seg), color=color, lw=lw, solid_capstyle="projecting", zorder=6)


def blob(cx, cy, w, h):
    th = np.linspace(0, 2 * np.pi, 240)
    r = 1 + 0.12 * np.sin(2 * th + 0.6) + 0.08 * np.cos(3 * th - 0.4) + 0.05 * np.sin(5 * th + 1.0)
    x, y = r * np.cos(th), r * np.sin(th)
    x, y = cx + w / 2 * x / np.abs(x).max(), cy + h / 2 * y / np.abs(y).max()
    return MPath(np.column_stack([x, y]), closed=True)


def heat(center, s=1.6):
    return lambda i, j: np.exp(-((i - center[0]) ** 2 + (j - center[1]) ** 2) / (2 * s * s))


def gray(v):  # 0 -> light tile, 1 -> mid gray
    a, b = np.array(to_rgb(CELL)), np.array(to_rgb("#a3a198"))
    return tuple(a + (b - a) * v)


# ---------------------------------------------------------------- a: cohorts and splits
panel(1, 137.5, "a", "Cohorts and splits")

box(1, 103.5, 85, 30.5, fc=BAND, ec="none", r=1.2, z=0)
run(3, 131, [("TCGA-BRCA", 7, INK, "bold"), ("development · tasks T1–T11", 6.3, MUTED, "normal")])
text(3, 127.6, f"{SLIDES_TCGA:,} slides · {sum(fold_patients.values()):,} patients · "
     f"{n_sites} tissue source sites in {n_folds} folds", 6.3, INK2)
fw, fg = (81 - (n_folds - 1) * 1.5) / n_folds, 1.5
roles = {0: "test", 1: "validation"}  # outer fold k is tested with fold k + 1 as inner validation
for k in range(n_folds):
    fc, tc = ROLE[roles.get(k, "training")]
    x0 = 3 + k * (fw + fg)
    box(x0, 109, fw, 15.5, fc=fc, ec=AXIS if fc == "white" else "none", r=0.8, z=2)
    text(x0 + fw / 2, 122.6, f"Fold {k + 1}", 6.3, tc, ha="center")
    for s in range(len(fold_sites[k])):
        ax.add_patch(Circle((x0 + 2.6 + (s % 4) * 3.2, 119.2 - (s // 4) * 2.4), 0.6,
                            fc=tc if fc != "white" else INK2, ec="none", zorder=4))
    text(x0 + fw / 2, 110.8, f"{fold_patients[k]} patients", 6, tc, ha="center")
x = 3
for role in ("test", "validation", "training"):
    fc, _ = ROLE[role]
    box(x, 105.1, 2.2, 2.2, fc=fc, ec=AXIS, lw=0.5, r=0.3, z=2)
    x = run(x + 3, 106.2, [(role, 6, INK2, "normal")], gap=2.2)

arrow(10, 103.5, 10, 100.2)
box(1, 87, 85, 13, fc=BAND, ec="none", r=1.2, z=0)
run(3, 97.6, [("External tests", 7, INK, "bold"),
              ("models trained on all of TCGA-BRCA, frozen, scored once", 6.3, MUTED, "normal")])
ew = (81 - 2 * 1.5) / 3
for k, (name, n) in enumerate(EXTERNAL):
    x0 = 3 + k * (ew + 1.5)
    box(x0, 88, ew, 7.2, ec=AXIS, z=2)
    text(x0 + ew / 2, 93.1, name, 6.5, weight="bold", ha="center")
    text(x0 + ew / 2, 90.2, n, 6.3, INK2, ha="center")

box(1, 70, 85, 14.5, fc=BAND, ec="none", r=1.2, z=0)
run(3, 82.2, [("CAMELYON16 + CAMELYON17", 7, INK, "bold"),
              ("focal · tasks F1, F2", 6.3, MUTED, "normal")])
text(3, 78.9, f"{sum(group_slides.values()):,} lymph-node slides · center-preserved "
     f"cross-validation over {len(groups)} center groups", 6.3, INK2)
scale, x0 = 81 / sum(group_slides.values()), 3
spans = defaultdict(list)
for j, g in enumerate(groups):
    w = group_slides[g] * scale
    fc, tc = ROLE[roles.get(j, "training")]
    box(x0 + 0.25, 73.4, w - 0.5, 3.6, fc=fc, ec=AXIS if fc == "white" else "none", lw=0.5, r=0.5, z=2)
    text(x0 + w / 2, 75.2, f"{group_slides[g]}", 6, tc, ha="center")
    spans[g.split("-")[0]].append((x0, x0 + w))
    x0 += w
for cohort, s in spans.items():
    text((s[0][0] + s[-1][1]) / 2, 71.6, cohort.replace("C", "CAMELYON"), 6, MUTED, ha="center")

# ---------------------------------------------------------------- b: processing with Trident
panel(91, 137.5, "b", f"Processing with Trident {cfg['trident']['release']}")
cols = [101.5, 124, 146.5, 169]
steps = [("Slide", "H&E whole-slide\nimage"),
         ("Tissue mask and QC", "pen marks removed;\nfocus check"),
         ("Tiles", f"kept if ≥{min_tissue:.0%} tissue,\nat each encoder's setting"),
         ("All-tile cache", "every tile encoded,\nonce per encoder")]
for k, (title, detail) in enumerate(steps):
    text(cols[k], 113.2, title, 6.5, weight="bold", ha="center")
    text(cols[k], 111.3, detail, 6, MUTED, ha="center", va="top")
    if k < 3:
        arrow(cols[k] + 8.8, 123, cols[k + 1] - 8.8, 123)

shape = blob(cols[0], 123, 15, 11)
ax.add_patch(PathPatch(shape, fc=TISSUE, ec="none", zorder=3))
shape = blob(cols[1], 123, 15, 11)
ax.add_patch(PathPatch(shape, fc=tint(TISSUE, 0.45), ec=INK2, lw=0.8, zorder=3))
shape = blob(cols[2], 123, 15, 11)
ax.add_patch(PathPatch(shape, fc=tint(TISSUE, 0.3), ec="none", zorder=3))
s, orange = 1.55, TILE_COLOR[128]
gx, gy = np.meshgrid(np.arange(cols[2] - 8, cols[2] + 8, s), np.arange(117, 129.5, s))
probe = (np.arange(5) + 0.5) / 5 * s
for x0, y0 in zip(gx.ravel(), gy.ravel()):
    pts = np.array([(x0 + u, y0 + v) for u in probe for v in probe])
    if shape.contains_points(pts).mean() >= min_tissue:
        ax.add_patch(Rectangle((x0, y0), s, s, fc=tint(orange, 0.18), ec=orange, lw=0.35, zorder=4))
encoders = [(e, int(round(g["patch_size"] * MPP[g["mag"]] / 2) * 2)) for g in grids.values()
            for e in g["encoders"]]
for k, (e, side) in enumerate(encoders):
    box(cols[3] - 7.5, 128.3 - k * 2.1, 15, 1.35, fc=TILE_COLOR[side], ec="none", r=0.4, z=3)

text(92, 102.4, "Tile settings, to scale", 6.5, weight="bold")
ax.plot([123, 123 + 100 * 10 / 256], [102.4, 102.4], color=INK, lw=1.0, solid_capstyle="butt")
text(127.9, 102.4, "100 µm", 6, INK2)
for k, (name, g) in enumerate(grids.items()):
    side = g["patch_size"] * MPP[g["mag"]]
    col = TILE_COLOR[int(round(side / 2) * 2)]
    a = side * 10 / 256  # 256 µm is drawn as 10 mm
    ax.add_patch(Rectangle((cols[k] - a / 2, 93.5 - a / 2), a, a, fc=tint(col, 0.2), ec=col, lw=1.0,
                           zorder=3))  # centered on one line
    text(cols[k], 86.3, f"{side:.0f} µm", 6.5, weight="bold", ha="center")
    text(cols[k], 84.4, f"{g['patch_size']} px at {g['mag']}×", 6, INK2, ha="center", va="top")
    text(cols[k], 81.9, "\n".join(ENCODER_NAMES[e] for e in g["encoders"]), 6, INK, ha="center", va="top")
    if g["mag"] == 10:
        text(cols[k], 79.3, "low-magnification\nview for A3–A5", 6, MUTED, ha="center", va="top",
             style="italic")
text(92, 72, "Sparse bags are drawn from the all-tile cache.", 6, MUTED)

# ---------------------------------------------------------------- c: reference and sparse arms
panel(1, 63.5, "c", "Exhaustive reference and sparse arms")
N = 6
box(1, 19, 23.5, 40, fc=BAND, ec="none", r=1.2, z=0)
minigrid(4.75, 38, 16, 7, lambda i, j: PICK)
text(2.8, 34.8, "A0", 7, weight="bold")
text(7.0, 34.8, "Exhaustive", 7)
text(2.8, 32.6, "every tissue tile;\nthe better of mean\npooling and gated\nABMIL on inner\nvalidation", 6,
     MUTED, va="top")

rx, ry, rh, icon = 28, 57.3, 6.25, 5.6
picks = {  # about 10% of the 36 tiles of an icon
    "A1": ({(0, 2), (2, 5), (3, 0), (5, 3)}, None),
    "A2": ({(1, 1), (1, 4), (4, 1), (4, 4)}, None),
    "A3": ({(4, 0), (1, 1), (4, 4), (1, 3)},
           lambda i, j: CELL if j <= 1 else ("#c9c7be" if i >= 3 else "#aeaca3")),
    "A4": ({(2, 2), (3, 4), (4, 3), (3, 1)}, None),
}
tumor = {(2, 2), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4), (4, 2), (4, 3), (4, 4)}
care = [{(3, 0), (3, 1), (4, 0), (4, 1)}, {(0, 4), (1, 4)}, {(5, 3), (5, 4)}]  # by weight
list_w = 54
hatch_y = ry - 6 * rh - rh / 2 + 0.25  # A6 and A7
box(rx - 1.2, hatch_y, list_w, 2 * rh - 0.5, fc=tint(HATCH, 0.06), ec=HATCH, lw=0.5, r=0.8, z=0,
    hatch="////")
for k, (arm, name, rule) in enumerate(ARMS):
    yc = ry - k * rh
    y0 = yc - icon / 2
    ax.add_patch(Rectangle((rx, y0), icon, icon, fc="white", ec="none", zorder=3))
    if arm in picks:
        chosen, base = picks[arm]
        color = lambda i, j, c=chosen, b=base: PICK if (i, j) in c else (b(i, j) if b else CELL)
        if arm == "A4":
            color = lambda i, j, c=chosen: PICK if (i, j) in c else (TISSUE if (i, j) in tumor else CELL)
        c = minigrid(rx, y0, icon, N, color, pad=0.07)
        if arm == "A4":
            outline(rx, y0, c, tumor, INK2, 0.6)
    elif arm in ("A5", "A6"):
        h = heat((4.2, 3.9) if arm == "A5" else (1.4, 1.3), 1.3 if arm == "A5" else 1.6)
        top = sorted(((h(i, j), (i, j)) for i in range(N) for j in range(N)), reverse=True)[:4]
        top = {cell for _, cell in top}
        minigrid(rx, y0, icon, N, lambda i, j: PICK if (i, j) in top else gray(h(i, j)), pad=0.07)
    else:  # A7: the top-weighted regions first
        chosen = care[0]
        shade = {cell: "#bdbbb2" for cell in care[1]} | {cell: "#cfcdc4" for cell in care[2]}
        c = minigrid(rx, y0, icon, N, lambda i, j: PICK if (i, j) in chosen else shade.get((i, j), CELL),
                     pad=0.07)
        for region in care:
            outline(rx, y0, c, region, INK2, 0.5)
    plate = {}  # keeps the hatch out of the labels of A6 and A7
    if arm in ("A6", "A7"):
        plate = dict(path_effects=[withStroke(linewidth=2.4, foreground=tint(HATCH, 0.06))])
    run(rx + icon + 1.8, yc + 1.2, [(arm, 7, INK, "bold"), (name, 7, INK, "normal")], **plate)
    text(rx + icon + 1.8, yc - 1.35, rule, 6, MUTED, **plate)
box(rx - 1.2, ry - rh / 2 + 0.25, list_w, rh - 0.5, fc="none", ec=INK, lw=1.0, r=0.8, z=7)
text(rx - 1.2 + list_w + 1.2, ry - 6.5 * rh + 0.25 + rh - 0.25, "← A6 and A7 need\n    every tile encoded,\n    so they save nothing",
     6, INK2, va="center")

box(84, 34.5, 25, 25.5, fc="white", ec=INK2, lw=0.7, ls=(0, (3, 2)), r=1.0, z=1)
text(85.5, 57.6, "EAGLE as released", 6.8, weight="bold")
text(85.5, 55.5, "2 µm per pixel; not on\nTrident tiles", 6, MUTED, va="top")
eagle = ["CTransPath screen", "CHIEF top 25 tiles", "Virchow2 on the 25", "mean embedding"]
for k, s in enumerate(eagle):
    yk = 48.4 - k * 3.9
    text(88.2, yk, s, 6.3, INK)
    if k < len(eagle) - 1:
        arrow(86.4, yk - 0.9, 86.4, yk - 3.0)

text(1, 14.6, f"{len(budgets['fractions']) + len(budgets['counts'])} budgets, for every sparse arm",
     6.5, weight="bold")
for row, (label, values, fmt) in enumerate([
        ("Fraction of tissue tiles", budgets["fractions"], lambda v: f"{v:.0%}"),
        ("Number of tiles", budgets["counts"], lambda v: f"{v:,}")]):
    yb = 9.6 - row * 5.2
    text(1, yb, label, 6, INK2)
    for k, v in enumerate(values):
        xb = 25 + k * 9.2
        primary = row == 0 and v == 0.10
        box(xb, yb - 1.7, 8.2, 3.4, fc="white", ec=INK if primary else AXIS, lw=1.0 if primary else 0.5,
            r=0.6, z=2)
        text(xb + 4.1, yb, fmt(v), 6.3, INK, "bold" if primary else "normal", ha="center")
kx = 25 + 6 * 9.2 + 0.6  # key: the outline that marks the primary endpoint
box(kx, 9.6 - 1.6, 3.2, 3.2, fc="white", ec=INK, lw=1.0, r=0.6, z=2)
text(kx + 4.4, 9.6, "Primary: A1 at 10%", 6.3, INK)

# ---------------------------------------------------------------- d: endpoints
panel(113, 63.5, "d", "Endpoints")
ends = [
    ("Δ, primary endpoint", "A1 at 10% minus A0, same encoder. Non-\n"
                            f"inferior if the lower 95% bound > −{MARGIN:g}"),
    ("Minimum non-inferior budget, $b^*$", "the smallest budget that is non-inferior,\n"
                                           "for each task and arm"),
    ("Flip rate, $F$", "share of patients whose sparse decision\ndiffers from the exhaustive one"),
    ("Lesion hit rate", "share of positive slides with at least one\nchosen tile centered in the lesion"),
    ("Wall-clock time per slide", "six stages, from opening the slide file\nto the slide-level output"),
]
gx0, gw, tx = 114.5, 15, 132
for k, (name, detail) in enumerate(ends):
    yc = 55.5 - k * 11.2
    text(tx, yc + 2.4, name, 7, weight="bold")
    text(tx, yc + 0.9, detail, 6, MUTED, va="top")
    box(gx0 - 0.5, yc - 4.4, gw + 1, 9.2, fc=BAND, ec="none", r=0.8, z=0)
    if k == 0:  # a confidence interval of Δ against the margin
        sx = lambda d: gx0 + 1 + (d + 0.035) / 0.05 * (gw - 2)
        ax.plot([sx(0), sx(0)], [yc - 2.4, yc + 3.4], color=AXIS, lw=0.8, zorder=3)
        ax.plot([sx(-MARGIN)] * 2, [yc - 2.4, yc + 3.4], color=INK2, lw=0.8, ls=(0, (2, 1.5)), zorder=3)
        ax.plot([sx(-0.012), sx(0.009)], [yc + 0.4] * 2, color=INK, lw=1.0, zorder=4)
        ax.plot(sx(-0.0015), yc + 0.4, "o", ms=3, mfc=INK, mec="white", mew=0.6, zorder=5)
        text(sx(0), yc - 3.6, "0", 5.5, MUTED, ha="center")
        text(sx(-MARGIN), yc - 3.6, f"−{MARGIN:g}", 5.5, MUTED, ha="center")
    elif k == 1:  # Δ against budget, crossing the margin
        b = np.arange(7)
        lo = -0.075 * np.exp(-0.75 * b) - 0.004
        sy = lambda d: yc - 2.6 + (d + 0.08) / 0.09 * 5.6
        bx = gx0 + 1.2 + b * (gw - 2.4) / 6
        ax.plot([gx0 + 0.6, gx0 + gw - 0.6], [sy(-MARGIN)] * 2, color=INK2, lw=0.8, ls=(0, (2, 1.5)),
                zorder=3)
        ax.plot(bx, sy(lo), color=INK2, lw=0.8, zorder=4)
        first = int(np.argmax(lo > -MARGIN))
        ax.plot(bx, sy(lo), "o", ms=2, mfc="white", mec=INK2, mew=0.6, zorder=5)
        ax.plot(bx[first], sy(lo[first]), "o", ms=3, mfc=INK, mec="white", mew=0.6, zorder=6)
        text(bx[first], sy(lo[first]) + 1.5, "$b^*$", 6, INK, ha="center", va="bottom")
    elif k == 2:  # decisions of A0 and the sparse pipeline; one patient flips
        a0 = [1, 0, 1, 1, 0, 1, 0]
        sp = [1, 0, 1, 0, 0, 1, 0]
        for j, (u, v) in enumerate(zip(a0, sp)):
            xj = gx0 + 1.6 + j * 1.95
            for yy, d in ((yc + 1.6, u), (yc - 1.6, v)):
                ax.add_patch(Circle((xj, yy), 0.62, fc=INK2 if d else "white", ec=INK2, lw=0.5, zorder=4))
            if u != v:
                box(xj - 1.05, yc - 2.8, 2.1, 5.6, fc="none", ec=INK, lw=0.8, r=0.5, z=5)
    elif k == 3:  # a lesion and one chosen tile whose center lies inside it
        c = minigrid(gx0 + 3.5, yc - 3.9, 8, 5, lambda i, j: PICK if (i, j) == (2, 1) else CELL, pad=0.08)
        ax.add_patch(Circle((gx0 + 3.5 + 1.9 * c, yc - 3.9 + 2.3 * c), 1.25 * c, fc="none", ec=INK,
                            lw=0.8, zorder=6))
        ax.plot(gx0 + 3.5 + 1.5 * c, yc - 3.9 + 2.5 * c, "o", ms=1.6, mfc="white", mec="none", zorder=7)
    else:  # the six timed stages
        widths = np.array([0.7, 1.0, 0.35, 1.5, 2.6, 0.3])
        x0 = gx0 + 0.8
        for j, wj in enumerate(widths / widths.sum() * (gw - 1.6)):
            ax.add_patch(Rectangle((x0, yc - 1.2), wj, 2.4, fc=["#b3b1a9", "#83817b"][j % 2], ec="white",
                                   lw=0.4, zorder=4))
            x0 += wj

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"fig_design.{ext}", dpi=300)
print("wrote", OUT / "fig_design.pdf")
