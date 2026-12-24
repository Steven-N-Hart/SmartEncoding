"""The BCNB tumor outlines on the detector tiles (G256l).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.annotations.bcnb

Each slide has a JSON file in `annotations.detector.bcnb_outline_dir` with "positive"
polygons in pixels of the JPEG, the frame of the Trident tiles; no file has a "negative"
polygon. The outlines are not exhaustive (Supplementary Methods, "Tumor detector (arm A4)"),
so they give tumor labels only: a tile is tumor when its center is inside a positive
polygon, and the other tiles get no label. The table records the official split of each
slide (`design_choices.bcnb_split`; train, val or test from `annotations.detector.bcnb_split_dir`).

Output: `paths.outputs.annotations`/bcnb_tile_labels.parquet (the label columns and
`split`), with provenance. An existing output is kept. The BCNB licence does not allow
redistribution of this table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.ops import unary_union

from aim1.annotations.tiles import COLUMNS, centers, job_rel, slide_tiles, write_table
from aim1.config import load_config
from aim1.tiling.run_trident import job_subdirs, plan_jobs

SPLITS = ("train", "val", "test")


def read_outlines(path: Path) -> list[Polygon]:
    """The positive polygons of one BCNB JSON file (fewer than three points are skipped)."""
    polygons = []
    for a in json.loads(Path(path).read_text()).get("positive", []):
        if len(a["vertices"]) >= 3:
            p = Polygon([(float(x), float(y)) for x, y in a["vertices"]])
            polygons.append(p if p.is_valid else make_valid(p))
    return polygons


def positive_tiles(coords, side: float, polygons) -> np.ndarray:
    """The tiles whose center is inside a positive polygon."""
    xy = centers(coords, side)
    if not len(polygons) or not len(xy):
        return np.array([], dtype=int)
    return np.flatnonzero(shapely.contains_xy(unary_union(polygons), xy[:, 0], xy[:, 1]))


def read_split(split_dir: Path) -> dict[str, str]:
    split = {}
    for name in SPLITS:
        for slide in (Path(split_dir) / f"{name}_id.txt").read_text().split():
            if slide in split:
                raise ValueError(f"BCNB slide {slide} is in two splits")
            split[slide] = name
    return split


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", nargs="*", help="only these BCNB slides (a check)")
    parser.add_argument("--out", help="output table (default: <annotations>/bcnb_tile_labels.parquet)")
    args = parser.parse_args(argv)
    cfg = load_config()
    d = cfg["annotations"]["detector"]
    manifest = pd.read_csv(cfg.output("manifests") / "bcnb.tsv", sep="\t", dtype={"slide_id": str})
    if args.slides:
        manifest = manifest[manifest["slide_id"].isin(args.slides)]
    split = read_split(Path(d["bcnb_split_dir"]))
    jobs = plan_jobs(manifest, cfg.output("trident"), job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
    tables, inputs = [], [Path(d["bcnb_split_dir"]) / f"{n}_id.txt" for n in SPLITS]
    for job in jobs:
        for stem in job.stems:
            outline = Path(d["bcnb_outline_dir"]) / f"{stem}.json"
            coords, side, coords_path = slide_tiles(cfg, job.job_dir, stem)
            index = positive_tiles(coords, side, read_outlines(outline))
            tables.append(pd.DataFrame({"cohort": "bcnb", "job_dir": job_rel(job.job_dir, cfg.output("trident")),
                                        "slide": stem, "tile_index": index, "label": "tumor",
                                        "source_class": "positive", "site": None, "split": split.get(stem)}))
            inputs += [outline, coords_path]
    table = pd.concat(tables, ignore_index=True)[[*COLUMNS, "split"]]
    missing = sorted(set(table["slide"][table["split"].isna()]))
    if missing:
        print(f"{len(missing)} slides with tumor tiles are in no split: {', '.join(missing)}")
    write_table(cfg, table, "bcnb_tile_labels", inputs, {"step": "bcnb_tile_labels", "slides": len(manifest)}, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
