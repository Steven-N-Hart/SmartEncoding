"""Shared steps of the detector tile labels (BCSS, TIGER and BCNB): the tiles of a slide on
the detector grid (`annotations.detector.grid`, G256l), the tiles that lie fully inside an
ROI, the class map (`design_choices.detector_classes`) and the output table.

A tile's center is its level-0 corner plus half its side (`design_choices.tile_label`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.tiling.grid_map import read_coords
from aim1.tiling.run_trident import coords_dir_name

COLUMNS = ["cohort", "job_dir", "slide", "tile_index", "label", "source_class", "site"]


def grid_dir(cfg) -> str:
    t = cfg["trident"]
    g = t["grids"][cfg["annotations"]["detector"]["grid"]]
    return coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])


def slide_tiles(cfg, job_dir: Path, stem: str) -> tuple[np.ndarray, float, Path]:
    """The Trident coordinates of a slide on the detector grid, the tile side and the file."""
    path = Path(job_dir) / grid_dir(cfg) / "patches" / f"{stem}_patches.h5"
    coords, side = read_coords(path)
    return coords, side, path


def centers(coords, side: float) -> np.ndarray:
    return np.asarray(coords, dtype=float).reshape(-1, 2) + side / 2


def fully_inside(coords, side: float, bounds) -> np.ndarray:
    """True for each tile whose whole square is inside the box (x0, y0, x1, y1)."""
    xy = np.asarray(coords, dtype=float).reshape(-1, 2)
    x0, y0, x1, y1 = bounds
    return (xy[:, 0] >= x0) & (xy[:, 1] >= y0) & (xy[:, 0] + side <= x1) & (xy[:, 1] + side <= y1)


def class_label(name: str, source: str, classes: dict) -> str | None:
    """The class label: "tumor", "non_tumor", or None for a class that gives no label."""
    if name in classes["tumor"].get(source, []):
        return "tumor"
    if name in classes["non_tumor"].get(source, []):
        return "non_tumor"
    return None


def tcga_site(slide_id: str) -> str:
    """The tissue source site, characters 6 and 7 of the barcode."""
    return slide_id.split("-")[1]


def job_rel(job_dir: Path, root: Path) -> str:
    """The job directory relative to the Trident root (the annotation-only job is outside it)."""
    job_dir = Path(job_dir)
    return str(job_dir.relative_to(root)) if job_dir.is_relative_to(root) else job_dir.name


def write_table(cfg, table: pd.DataFrame, name: str, inputs: list[Path], extra: dict, out=None) -> Path:
    """Write <annotations>/<name>.parquet with provenance; an existing output is kept."""
    out = check_output(cfg, out or cfg.output("annotations") / f"{name}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    write_provenance(out, inputs=inputs, config_path=cfg.path, extra=extra)
    counts = table.groupby(["cohort", "label"], dropna=False).size()
    print(counts.to_string())
    print(f"{table['slide'].nunique()} slides, {len(table)} labelled tiles: {out}")
    return out
