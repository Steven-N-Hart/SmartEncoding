"""The check behind the CAMELYON lesion merge gap: the gaps between lesion parts.

Run from the root of the repository, after `source configs/env.sh`, when
`aim1.annotations.camelyon` has written the lesion tiles:

    uv run python -m aim1.annotations.lesion_gaps

For each positive CAMELYON slide with contours, the lesion (the lesion polygons minus the
exclusion polygons) has parts: its connected polygons. All distances are in µm.

- The gap of a part is the edge-to-edge distance to the nearest other part.
- Merging the parts whose gap is at most t (single linkage) gives clusters. d(t) is the largest
  Feret diameter over the clusters. d(0) treats each part as a lesion (unless two parts touch);
  `aim1.annotations.camelyon` uses d(`merge_gap_um`), which is the `d_mm` of the lesion table
  that this check reads (`d_table_mm` in its output).
- t_micro and t_macro are the smallest t with d(t) above the first and the last bound of
  `size_strata_mm` (0.2 mm and 2 mm). If the slide is already above the bound, t is 0. If no
  merge up to `gap_check.max_gap_um` gets it there, t is empty.

Outputs, in `paths.outputs.annotations`/lesion_gaps/v1, with provenance:

- `parts.tsv`: one row for each lesion part (area, Feret diameter, gap).
- `slides.tsv`: one row for each slide (t_micro, t_macro and d(t) at each `gap_check.report_um`).
- `lesion_gaps.png`: the gaps and t_micro, t_macro of the slides with exhaustive contours.
  `--plot` makes it from the two tables.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from shapely import STRtree

from aim1.annotations.asap import read_asap
from aim1.annotations.camelyon import LESION_TABLE, d_at, hull_points, lesion_parts, lesion_region, merge_profile
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

VERSION = "v1"


def nearest_gaps(parts: np.ndarray) -> np.ndarray:
    """The edge-to-edge distance from each part to its nearest other part (inf for a single part)."""
    if len(parts) < 2:
        return np.full(len(parts), np.inf)
    (i, _), dist = STRtree(parts).query_nearest(parts, exclusive=True, return_distance=True, all_matches=False)
    gaps = np.full(len(parts), np.inf)
    gaps[i] = dist
    return gaps


def t_for(ts: np.ndarray, ds: np.ndarray, bound: float) -> float:
    """The smallest merge gap t with d(t) above the bound; NaN if no merge in the profile gets there."""
    above = ds > bound
    return float(ts[np.argmax(above)]) if above.any() else float("nan")


STRATA = {"macro": "#2a78d6", "micro": "#eb6834", "itc": "#1baf7a"}   # categorical slots 1-3
COHORT_LINES = {"camelyon16": "-", "camelyon17": "--"}
INK2, MUTED, GRID = "#52514e", "#898781", "#e1e0d9"


def share_at_or_below(t: pd.Series, x: np.ndarray) -> np.ndarray:
    """The percentage of all slides whose t is at most x. A slide with NaN never is, but it counts."""
    return 100 * np.searchsorted(np.sort(t.dropna().to_numpy()), x, side="right") / len(t)


def plot(parts: pd.DataFrame, slides: pd.DataFrame, bounds_mm: list[float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    parts, slides = parts[parts["exhaustive"]], slides[slides["exhaustive"]]
    x = np.geomspace(1, 1e4, 801)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(1, 1e4)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for t in (100, 200):
            ax.axvline(t, color=MUTED, lw=0.8, ls=":")

    ax = axes[0]
    bins = np.geomspace(1, 1e4, 17)
    notes = []
    for stratum in ("macro", "micro"):
        q = parts[(parts["cohort"] == "camelyon16") & (parts["release_stratum"] == stratum)]
        gap = q["gap_um"][np.isfinite(q["gap_um"])]
        touching = gap == 0
        h, _ = np.histogram(np.clip(gap[~touching], 1, 1e4 * 0.999), bins)
        ax.stairs(100 * h / len(gap), bins, color=STRATA[stratum], lw=2,
                  label=f"{stratum} slides ({len(gap):,} parts)")
        notes.append(f"{stratum}: {100 * touching.mean():.0f} %")
    ax.set_xlabel("Gap to the nearest other part (µm)")
    ax.set_ylabel("Parts (%)")
    ax.set_title("a  Lesion parts, CAMELYON16", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.98, 0.70, "Touching (gap 0), not shown:\n" + "\n".join(notes), transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=INK2)

    for ax, column, bound, strata in ((axes[1], "t_macro_um", bounds_mm[-1], ("macro", "micro")),
                                      (axes[2], "t_micro_um", bounds_mm[0], ("micro", "itc"))):
        for cohort, ls in COHORT_LINES.items():
            for stratum in strata:
                q = slides[(slides["cohort"] == cohort) & (slides["release_stratum"] == stratum)]
                if len(q):
                    ax.plot(x, share_at_or_below(q[column], x), color=STRATA[stratum], ls=ls, lw=2)
        ax.set_ylim(-2, 102)
        ax.set_xlabel("Merge distance t (µm)")
        ax.set_ylabel(f"Slides with d(t) > {bound:g} mm (%)")
    axes[1].set_title("b  Called macrometastasis after merging", loc="left", fontsize=10)
    axes[2].set_title("c  Called micrometastasis or larger after merging", loc="left", fontsize=10)

    counts = slides.groupby(["cohort", "release_stratum"]).size()
    handles = [Line2D([], [], color=c, lw=2, label=f"release {s.replace('itc', 'ITC')}") for s, c in STRATA.items()]
    handles += [Line2D([], [], color=INK2, lw=2, ls=ls, label=c.upper())
                for c, ls in COHORT_LINES.items()]
    fig.legend(handles=handles, loc="outside upper center", ncols=5, frameon=False, fontsize=8)
    fig.text(0.5, -0.03, "Slides with exhaustive contours: " + "; ".join(
        f"{c.upper()} " + ", ".join(f"{n} {s.replace('itc', 'ITC')}" for s, n in counts[c].items())
        for c in COHORT_LINES) + ".  Dotted lines: t = 100 and 200 µm.",
        ha="center", fontsize=8, color=INK2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="make lesion_gaps.png from the existing tables")
    args = parser.parse_args(argv)
    cfg = load_config()
    a = cfg["annotations"]["camelyon"]
    g = a["gap_check"]
    out_dir = cfg.output("annotations") / "lesion_gaps" / VERSION
    if args.plot:
        figure = check_output(cfg, out_dir / "lesion_gaps.png")
        tables = [out_dir / "parts.tsv", out_dir / "slides.tsv"]
        plot(*(pd.read_csv(p, sep="\t") for p in tables), a["size_strata_mm"], figure)
        write_provenance(figure, inputs=tables, config_path=cfg.path, extra={"step": "lesion_gaps"})
        print(figure)
        return 0
    outs = {name: check_output(cfg, out_dir / name) for name in ("parts.tsv", "slides.tsv")}
    lesions_path = cfg.output("annotations") / LESION_TABLE
    lesions = pd.read_csv(lesions_path, sep="\t")
    lesions = lesions[lesions["has_contours"]]
    manifests = [cfg.output("manifests") / f"{c}.tsv" for c in ("camelyon16", "camelyon17")]
    slides = pd.concat([pd.read_csv(p, sep="\t", dtype={"slide_id": str}) for p in manifests], ignore_index=True)
    slides["slide"] = slides["path"].map(lambda p: Path(p).stem)
    lesions = lesions.merge(slides[["cohort", "slide", "mpp_x"]], on=["cohort", "slide"], how="left", validate="1:1")
    xml_dirs = {"camelyon16": Path(cfg["cohorts"]["camelyon16"]["annotation_dir"]),
                "camelyon17": Path(a["camelyon17_annotation_dir"])}
    lo, hi = 1000 * a["size_strata_mm"][0], 1000 * a["size_strata_mm"][-1]

    part_rows, slide_rows, inputs = [], [], [lesions_path, *manifests]
    for r in lesions.itertuples():
        xml = xml_dirs[r.cohort] / f"{r.slide}.xml"
        inputs.append(xml)
        parts = lesion_parts(lesion_region(read_asap(xml), a["lesion_group"], a["exclusion_group"]), r.mpp_x)
        gaps = nearest_gaps(parts)
        for p, gap in zip(parts, gaps):
            part_rows.append({"cohort": r.cohort, "slide": r.slide, "release_stratum": r.release_stratum,
                              "exhaustive": r.exhaustive, "area_um2": p.area,
                              "feret_um": float(pdist(hull_points(np.asarray(p.exterior.coords))).max()), "gap_um": gap})
        ts, ds = merge_profile(parts, g["max_gap_um"])
        row = {"cohort": r.cohort, "slide": r.slide, "release_stratum": r.release_stratum, "exhaustive": r.exhaustive,
               "parts": len(parts), "lesion_area_mm2": r.lesion_area_mm2, "d_table_mm": r.d_mm,
               "t_micro_um": t_for(ts, ds, lo), "t_macro_um": t_for(ts, ds, hi)}
        row.update({f"d_{t:g}um_mm": d_at(ts, ds, t) / 1000 for t in g["report_um"]})
        slide_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    parts_table, slide_table = pd.DataFrame(part_rows), pd.DataFrame(slide_rows)
    parts_table.to_csv(outs["parts.tsv"], sep="\t", index=False, float_format="%.6g")
    slide_table.to_csv(outs["slides.tsv"], sep="\t", index=False, float_format="%.6g")
    extra = {"step": "lesion_gaps", "camelyon": a}
    for path in outs.values():
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
    print(f"{len(slide_table)} slides, {len(parts_table)} lesion parts -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
