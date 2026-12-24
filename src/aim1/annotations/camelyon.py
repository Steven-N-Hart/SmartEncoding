"""The CAMELYON lesion tiles, lesion area, largest lesion dimension and size stratum.

Run from the root of the repository, after `source configs/env.sh`, when the CAMELYON
tile coordinates are written:

    uv run python -m aim1.annotations.camelyon

For each positive CAMELYON16 and CAMELYON17 slide that the slide quality control keeps:

- The lesion is the union of the polygons of `annotations.camelyon.lesion_group` minus
  the polygons of `exclusion_group` (normal tissue inside a tumor outline), from the
  ASAP XML file in level-0 pixels.
- On each grid, a tile is in the lesion when its center is inside the lesion.
  L is the number of lesion tiles, and N the number of tiles.
- The lesion area is in mm². The parts of the region are its connected polygons. Parts at
  most `merge_gap_um` apart (edge to edge, single linkage) are one lesion. The largest
  dimension d is the largest Feret diameter over the lesions, in mm; it gives the size
  stratum of Supplementary Table 7 (`size_strata_mm`).
- A slide has exhaustive contours unless the CAMELYON16 README lists it or it has no
  XML file. The lesion-size analysis (main text, section on lesion size) uses only slides
  with exhaustive contours for hit rates and size.

Outputs, in `paths.outputs.annotations`, with provenance; an existing output is kept:

- `camelyon_lesions_v2.tsv`: one row for each positive slide.
- `camelyon_tile_labels.parquet`: one row for each lesion tile on each grid (`tile_index`
  is the row of the Trident coordinates file). Every other tile of a negative slide or of
  a slide with exhaustive contours is non-tumor (Supplementary Methods, "Tumor detector
  (arm A4)").
- `non_exhaustive.tsv`: the positive slides without exhaustive contours, with the reason.

The merge changes only d and the lesion count. `--lesion-table-only` writes only the lesion table.
"""
from __future__ import annotations

import argparse
import re
import sys
from bisect import bisect_left
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import shapely
from scipy.spatial.distance import pdist
from shapely import STRtree, contains_xy, make_valid, prepare, union_all
from shapely.affinity import scale
from shapely.geometry import MultiPoint, Polygon

from aim1.annotations.asap import read_asap
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

COHORTS = ("camelyon16", "camelyon17")
LESION_TABLE = "camelyon_lesions_v2.tsv"


def lesion_region(groups: dict, lesion_group: str, exclusion_group: str):
    """The lesion polygons minus the exclusion polygons, as one geometry."""
    lesion = union_all(groups.get(lesion_group, []))
    if lesion.is_empty:
        return Polygon()
    excluded = union_all(groups.get(exclusion_group, []))
    return make_valid(lesion.difference(excluded) if not excluded.is_empty else lesion)


def in_lesion(coords: np.ndarray, side: float, region) -> np.ndarray:
    """True for each tile whose center (corner plus half the side) is inside the region."""
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    if region.is_empty or not len(coords):
        return np.zeros(len(coords), dtype=bool)
    prepare(region)
    return contains_xy(region, coords[:, 0] + side / 2, coords[:, 1] + side / 2)


def lesion_parts(region, um_per_px: float) -> np.ndarray:
    """The polygons of the region that have an area, scaled from level-0 pixels to µm."""
    parts = [p for g in shapely.get_parts(region) for p in shapely.get_parts(g)]
    parts = [p for p in parts if p.geom_type == "Polygon" and p.area > 0]
    return np.array([scale(p, um_per_px, um_per_px, origin=(0, 0)) for p in parts], dtype=object)


def gap_edges(parts: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each pair of parts (i < j) at most max_gap apart, with its edge-to-edge gap."""
    i, j = STRtree(parts).query(parts, predicate="dwithin", distance=max_gap)
    keep = i < j
    i, j = i[keep], j[keep]
    return i, j, shapely.distance(parts[i], parts[j])


def hull_points(points: np.ndarray) -> np.ndarray:
    """The vertices of the convex hull of the points; their largest distance is the Feret diameter."""
    hull = MultiPoint(points).convex_hull
    return np.asarray(getattr(hull, "exterior", hull).coords)


def merge_profile(parts: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Single linkage of the parts, up to a gap of max_gap. Returns the merge gaps t (starting with
    0, no merge) and the largest Feret diameter over the groups after each merge, d(t). Both are
    non-decreasing."""
    if not len(parts):
        return np.array([0.0]), np.array([0.0])
    hulls = [hull_points(np.asarray(p.exterior.coords)) for p in parts]
    feret = [float(pdist(h).max()) for h in hulls]
    parent = list(range(len(parts)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    ts, ds = [0.0], [max(feret)]
    i, j, gaps = gap_edges(parts, max_gap)
    for k in np.argsort(gaps, kind="stable"):
        a, b = root(i[k]), root(j[k])
        if a == b:
            continue
        parent[b] = a
        hulls[a] = hull_points(np.vstack([hulls[a], hulls[b]]))
        feret[a] = float(pdist(hulls[a]).max())
        ts.append(float(gaps[k]))
        ds.append(max(ds[-1], feret[a]))
    return np.array(ts), np.array(ds)


def d_at(ts: np.ndarray, ds: np.ndarray, t: float) -> float:
    """d(t): the largest Feret diameter after all merges with a gap of at most t."""
    return float(ds[np.searchsorted(ts, t, side="right") - 1])


def lesion_size(region, um_per_px: float, merge_gap_um: float) -> tuple[int, float]:
    """The number of lesions and the largest Feret diameter over them, in µm. A lesion is a group of
    parts of the region whose gaps are at most merge_gap_um (single linkage)."""
    parts = lesion_parts(region, um_per_px)
    ts, ds = merge_profile(parts, merge_gap_um)
    return len(parts) - (len(ts) - 1), float(ds[-1])


def size_stratum(d_mm: float, bounds: list[float]) -> str:
    """The Supplementary Table 7 stratum of a largest lesion dimension; each upper bound is in its stratum."""
    names = ["itc", *(f"micro_{lo:g}-{hi:g}" for lo, hi in zip(bounds[:-1], bounds[1:])), "macro"]
    return names[bisect_left(bounds, d_mm)]


def non_exhaustive_slides(readme: str) -> list[str]:
    """The tumor slides that the CAMELYON16 README lists as not exhaustively annotated."""
    start = readme.index("not exhaustive")
    end = readme.find("intentionally removed", start)
    return re.findall(r"^\* (tumor_\d+)", readme[start:end if end > 0 else None], flags=re.M)


def read_coords(path: Path) -> tuple[np.ndarray, float]:
    with h5py.File(path) as f:
        return f["coords"][:], float(f["coords"].attrs["patch_size_level0"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exclusions", help="slide exclusion table (default: <qc>/excluded_slides_v2.csv)")
    parser.add_argument("--lesion-table-only", action="store_true", help=f"write only {LESION_TABLE}")
    args = parser.parse_args(argv)
    cfg = load_config()
    a, t = cfg["annotations"]["camelyon"], cfg["trident"]
    out_dir = cfg.output("annotations")
    names = [LESION_TABLE] + ([] if args.lesion_table_only else ["camelyon_tile_labels.parquet", "non_exhaustive.tsv"])
    outs = {name: check_output(cfg, out_dir / name) for name in names}
    manifests = [cfg.output("manifests") / f"{c}.tsv" for c in COHORTS]
    slides = pd.concat([pd.read_csv(p, sep="\t", dtype={"slide_id": str}) for p in manifests], ignore_index=True)
    labels_path = cfg.output("labels") / "camelyon_labels.parquet"
    labels = pd.read_parquet(labels_path)[["cohort", "slide_id", "stratum"]]
    exclusions_path = Path(args.exclusions) if args.exclusions else cfg.output("qc") / "excluded_slides_v2.csv"
    excluded = pd.read_csv(exclusions_path, dtype={"slide_id": str})
    excluded = set(zip(*excluded[excluded["status"] == "excluded"][["cohort", "slide_id"]].values.T))
    root = cfg.output("trident")
    jobs = {j.cohort: j for j in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])}
    xml_dirs = {"camelyon16": Path(cfg["cohorts"]["camelyon16"]["annotation_dir"]),
                "camelyon17": Path(a["camelyon17_annotation_dir"])}
    readme_list = set(non_exhaustive_slides(Path(a["readme"]).read_text()))
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}

    positive = slides.merge(labels, on=["cohort", "slide_id"], how="left")
    positive = positive[positive["stratum"].notna() & (positive["stratum"] != "negative")]
    rows, tiles, gaps, inputs = [], [], [], [*manifests, labels_path, exclusions_path]
    for r in positive.sort_values(["cohort", "slide_id"]).itertuples():
        if (r.cohort, r.slide_id) in excluded:
            continue
        job, stem = jobs[r.cohort], Path(r.path).stem
        xml = xml_dirs[r.cohort] / f"{stem}.xml"
        row = {"cohort": r.cohort, "slide": stem, "job_dir": str(job.job_dir.relative_to(root)),
               "release_stratum": r.stratum, "has_contours": xml.is_file()}
        reason = "no contour file" if not xml.is_file() else (
            "CAMELYON16 README: not exhaustively annotated" if stem in readme_list else "")
        row["exhaustive"] = reason == ""
        if reason:
            gaps.append({"cohort": r.cohort, "slide": stem, "reason": reason})
        if xml.is_file():
            inputs.append(xml)
            region = lesion_region(read_asap(xml), a["lesion_group"], a["exclusion_group"])
            lesions, d_um = lesion_size(region, r.mpp_x, a["merge_gap_um"])
            d_mm = d_um / 1000
            row.update({"lesions": lesions, "lesion_area_mm2": region.area * r.mpp_x ** 2 / 1e6, "d_mm": d_mm,
                        "size_stratum": size_stratum(d_mm, a["size_strata_mm"])})
            for g, d in grid_dirs.items():
                coords, side = read_coords(job.job_dir / d / "patches" / f"{stem}_patches.h5")
                member = in_lesion(coords, side, region)
                row.update({f"N_{g}": len(coords), f"L_{g}": int(member.sum())})
                tiles.append(pd.DataFrame({"cohort": r.cohort, "job_dir": row["job_dir"], "slide": stem, "grid": g,
                                           "tile_index": np.flatnonzero(member), "label": "tumor"}))
        rows.append(row)

    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(outs[LESION_TABLE], sep="\t", index=False, float_format="%.6g")
    if not args.lesion_table_only:
        pd.concat(tiles, ignore_index=True).to_parquet(outs["camelyon_tile_labels.parquet"], index=False)
        pd.DataFrame(gaps, columns=["cohort", "slide", "reason"]).to_csv(outs["non_exhaustive.tsv"], sep="\t", index=False)
    extra = {"step": "camelyon_lesions", "camelyon": a}
    for path in outs.values():
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
    print(f"{len(table)} positive slides; {int(table['exhaustive'].sum())} with exhaustive contours; "
          f"{len(gaps)} without (non_exhaustive.tsv)")
    print(pd.crosstab(table["size_stratum"].fillna("no contours"), table["release_stratum"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
