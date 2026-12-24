"""The BCSS tissue masks on the detector tiles (G256l) of their parent TCGA slides.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.annotations.bcss

Each mask in `cohorts.bcss.mask_dir` covers the box [xmin, xmax) x [ymin, ymax) of
`annotations.detector.bcss_bounds`, in level-0 pixels of the TCGA .svs. The box has the
mask's width and height times a scale that differs from the "MPP" in the file name, so
the scale comes from the box. A tile gets a label only when its whole square is inside the
box. It takes the mask class at its center (`annotations.detector.bcss_codes`), mapped with
the lists in `design_choices.detector_classes`; the other classes, including outside_roi
(0), give no label. The parent slide comes from the match table
(`annotations.detector.matches`): a TCGA-BRCA slide, or the annotation-only slide, whose
frame is the .svs divided by `bcss_frame_downsample`.

Output: `paths.outputs.annotations`/bcss_tile_labels.parquet (cohort, job_dir, slide,
tile_index, label, source_class, site), with provenance. An existing output is kept.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aim1.annotations.tiles import (COLUMNS, centers, class_label, fully_inside, job_rel, slide_tiles,
                                    tcga_site, write_table)
from aim1.config import load_config
from aim1.tiling.run_trident import job_subdirs, plan_jobs


def label_bcss(coords, side: float, mask: np.ndarray, bounds, codes: dict[int, str], classes: dict,
               downsample: float = 1) -> pd.DataFrame:
    """The labelled tiles of one ROI. `bounds` (xmin, ymin, xmax, ymax) are in the frame of
    the .svs; the tiles are in a frame `downsample` times smaller."""
    coords = np.asarray(coords).reshape(-1, 2)
    x0, y0, x1, y1 = (float(b) for b in bounds)
    index = np.flatnonzero(fully_inside(coords, side, (x0 / downsample, y0 / downsample,
                                                       x1 / downsample, y1 / downsample)))
    c = centers(coords[index], side) * downsample
    h, w = mask.shape
    u = np.clip(np.floor((c[:, 0] - x0) * w / (x1 - x0)).astype(int), 0, w - 1)
    v = np.clip(np.floor((c[:, 1] - y0) * h / (y1 - y0)).astype(int), 0, h - 1)
    names = [codes[int(code)] for code in mask[v, u]]
    labels = [class_label(n, "bcss", classes) for n in names]
    rows = [(int(i), n, lab) for i, n, lab in zip(index, names, labels) if lab is not None]
    return pd.DataFrame(rows, columns=["tile_index", "source_class", "label"])


def read_codes(path: Path) -> dict[int, str]:
    codes = pd.read_csv(path, sep="\t")
    return dict(zip(codes["GT_code"].astype(int), codes["label"]))


def bcss_parents(cfg, matches: Path) -> pd.DataFrame:
    """One row for each BCSS mask: mask file, box, Trident job directory, slide stem, downsample."""
    d = cfg["annotations"]["detector"]
    m = pd.read_csv(matches, sep="\t", dtype=str)
    m = m[m["annotation_cohort"] == "bcss"]
    bounds = pd.read_csv(d["bcss_bounds"], index_col=0)
    tcga = pd.read_csv(cfg.output("manifests") / "tcga_brca.tsv", sep="\t", dtype={"slide_id": str})
    jobs = plan_jobs(tcga, cfg.output("trident"), job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
    tcga_job = {s: j.job_dir for j in jobs for s in j.stems}
    rows = []
    for r in m.itertuples():
        mask = re.search(r"mask (\S+\.png)", r.annotation_notes).group(1)
        key = mask.split("_")[0]
        b = bounds.loc[key]
        if not re.search(rf"xmin{b.xmin}_ymin{b.ymin}_", mask):
            raise ValueError(f"{mask}: the box in the file name differs from {d['bcss_bounds']}")
        stem = Path(r.processing_path).stem
        if r.action == "use_tcga":
            job_dir, downsample = tcga_job[stem], 1
        elif r.action == "annotation_only":
            if key not in d["bcss_frame_downsample"]:
                raise ValueError(f"{key}: an annotation-only slide needs bcss_frame_downsample")
            job_dir, downsample = Path(cfg["paths"]["work_root"]) / "trident/annotation_only", d["bcss_frame_downsample"][key]
        else:
            raise ValueError(f"{key}: unknown action {r.action}")
        rows.append({"key": key, "mask": Path(cfg["cohorts"]["bcss"]["mask_dir"]) / mask,
                     "bounds": (b.xmin, b.ymin, b.xmax, b.ymax), "job_dir": Path(job_dir), "slide": stem,
                     "downsample": downsample})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", nargs="*", help="only these BCSS slides, e.g. TCGA-A1-A0SK-DX1 (a check)")
    parser.add_argument("--out", help="output table (default: <annotations>/bcss_tile_labels.parquet)")
    args = parser.parse_args(argv)
    cfg = load_config()
    d = cfg["annotations"]["detector"]
    matches = Path(d["matches"])
    parents = bcss_parents(cfg, matches)
    if args.keys:
        parents = parents[parents["key"].isin(args.keys)]
    codes, classes = read_codes(Path(d["bcss_codes"])), cfg["design_choices"]["detector_classes"]
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    tables, inputs = [], [matches, Path(d["bcss_bounds"]), Path(d["bcss_codes"])]
    try:
        for p in parents.itertuples():
            coords, side, coords_path = slide_tiles(cfg, p.job_dir, p.slide)
            t = label_bcss(coords, side, np.asarray(Image.open(p.mask)), p.bounds, codes, classes, p.downsample)
            tables.append(t.assign(cohort="bcss", job_dir=job_rel(p.job_dir, cfg.output("trident")),
                                   slide=p.slide, site=tcga_site(p.slide)))
            inputs += [p.mask, coords_path]
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    table = pd.concat(tables, ignore_index=True)[COLUMNS] if tables else pd.DataFrame(columns=COLUMNS)
    write_table(cfg, table, "bcss_tile_labels", inputs, {"step": "bcss_tile_labels", "masks": len(parents)}, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
