"""The TIGER annotations on the detector tiles (G256l).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.annotations.tiger rois   # WSIROIS tissue classes
    uv run python -m aim1.annotations.tiger bulk   # WSIBULK tumor-bulk outlines (held out)

ROIs. For each slide in `cohorts.tiger.wsirois_xml_dir`, the "roi" rectangles of
the XML show where the tissue classes are annotated. A tile gets a label only when its
whole square is inside the ROIs. It takes the class of the TIGER class mask
(`annotations.detector.tiger_mask_dir`, same frame as the image) at its center, read at
level 0, because the lower levels of the masks average the labels. The lists in
`design_choices.detector_classes` map the class; mask value 0, in-situ tumor and the other
classes give no label. RUMC and JB slides are tiled on the TIGER image. A TIGER TCGA slide
is tiled on its TCGA .svs (found in the match table, `annotations.detector.matches`), which
is the TIGER image enlarged by a whole factor (`svs_factor`); the annotation-only slide is
tiled on the TIGER image.

Tumor bulk. Every tile of the 93 WSIBULK slides is `outside_bulk` when its center is
outside every "tumor-bulk" outline, and `inside_bulk` otherwise. The table records the center
(site RUMC or JB) and, for JB, the slide type (suffix B: biopsy; S: resection). No detector
fit uses these tiles.

Output: `paths.outputs.annotations`/tiger_tile_labels.parquet and tiger_bulk_tile_labels.parquet,
with provenance. An existing output is kept.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import shapely
from shapely.affinity import scale
from shapely.ops import unary_union

from aim1.annotations.asap import read_asap
from aim1.annotations.tiles import COLUMNS, centers, class_label, job_rel, slide_tiles, tcga_site, write_table
from aim1.config import load_config
from aim1.tiling.run_trident import job_subdirs, plan_jobs

SLIDE_TYPE = {"B": "biopsy", "S": "resection"}


def svs_factor(w_svs: int, h_svs: int, w_tif: int, h_tif: int) -> int:
    """The whole factor k by which the TCGA .svs is larger than the TIGER image."""
    k = round(w_svs / w_tif)
    if k < 1 or abs(w_svs - k * w_tif) > k or abs(h_svs - k * h_tif) > k:
        raise ValueError(f"{w_svs} x {h_svs} is not a whole multiple of {w_tif} x {h_tif}")
    return k


def label_roi_tiles(coords, side: float, rois, mask_at, codes: dict[int, str], classes: dict,
                    factor: int = 1) -> pd.DataFrame:
    """The labelled tiles of one slide. `rois` are in the TIGER frame; the tiles are in a frame
    `factor` times larger; `mask_at` gives the mask value at points of the TIGER frame."""
    coords = np.asarray(coords, dtype=float).reshape(-1, 2)
    empty = pd.DataFrame(columns=["tile_index", "source_class", "label"])
    if not len(rois) or not len(coords):
        return empty
    roi = unary_union([scale(r, factor, factor, origin=(0, 0)) for r in rois])
    boxes = shapely.box(coords[:, 0], coords[:, 1], coords[:, 0] + side, coords[:, 1] + side)
    index = np.flatnonzero(shapely.covers(roi, boxes))
    if not len(index):
        return empty
    values = mask_at(centers(coords[index], side) / factor)
    names = [None if int(v) == 0 else codes[int(v)] for v in values]
    rows = [(int(i), n, class_label(n, "tiger", classes)) for i, n in zip(index, names) if n is not None]
    return pd.DataFrame([r for r in rows if r[2] is not None], columns=["tile_index", "source_class", "label"])


def bulk_labels(coords, side: float, outlines) -> np.ndarray:
    xy = centers(coords, side)
    if not len(outlines):
        return np.full(len(xy), "outside_bulk", dtype=object)
    inside = shapely.contains_xy(unary_union(outlines), xy[:, 0], xy[:, 1])
    return np.where(inside, "inside_bulk", "outside_bulk").astype(object)


class MaskReader:
    """Values of a TIGER class mask at level 0 (its lower levels average the labels)."""

    def __init__(self, path: Path):
        self.slide = openslide.OpenSlide(str(path))

    def __call__(self, points) -> np.ndarray:
        return np.array([np.asarray(self.slide.read_region((int(x), int(y)), 0, (1, 1)))[0, 0, 0]
                         for x, y in np.floor(points)], dtype=int)


def _jobs(cfg, manifest: pd.DataFrame) -> dict[str, Path]:
    jobs = plan_jobs(manifest, cfg.output("trident"), job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
    return {s: j.job_dir for j in jobs for s in j.stems}


def roi_slides(cfg) -> pd.DataFrame:
    """One row for each WSIROIS XML: the Trident job, the tile stem, the factor and the site."""
    d, tiger_dirs = cfg["annotations"]["detector"], cfg["cohorts"]["tiger"]
    tiger = pd.read_csv(cfg.output("manifests") / "tiger.tsv", sep="\t", dtype={"slide_id": str}).set_index("slide_id")
    tcga = pd.read_csv(cfg.output("manifests") / "tcga_brca.tsv", sep="\t", dtype={"slide_id": str})
    m = pd.read_csv(d["matches"], sep="\t", dtype=str)
    m = m[m["annotation_cohort"] == "tiger"].set_index("annotation_slide_id")
    tiger_job = _jobs(cfg, tiger.reset_index()[lambda t: ~t["site"].str.startswith("TCGA")])
    tcga_job, tcga_path = _jobs(cfg, tcga), dict(zip(tcga["slide_id"], tcga["path"]))
    rows = []
    for xml in sorted(Path(tiger_dirs["wsirois_xml_dir"]).glob("*.xml")):
        stem, tif = xml.stem, tiger.loc[xml.stem, "path"]
        if stem.startswith("TCGA"):
            match = m.loc[stem]
            if match["action"] == "use_tcga":
                slide = match["tcga_slide_id"]
                w_svs, h_svs = openslide.OpenSlide(tcga_path[slide]).dimensions
                factor = svs_factor(w_svs, h_svs, *openslide.OpenSlide(tif).dimensions)
                job_dir = tcga_job[slide]
            elif match["action"] == "annotation_only":
                slide, factor = Path(match["processing_path"]).stem, 1
                job_dir = Path(cfg["paths"]["work_root"]) / "trident/annotation_only"
            else:
                raise ValueError(f"{stem}: unknown action {match['action']}")
            site = tcga_site(stem)
        else:
            slide, factor, job_dir, site = stem, 1, tiger_job[stem], tiger.loc[stem, "site"]
        rows.append({"xml": xml, "mask": Path(d["tiger_mask_dir"]) / f"{stem}.tif", "job_dir": Path(job_dir),
                     "slide": slide, "factor": factor, "site": site})
    return pd.DataFrame(rows)


def run_rois(cfg, slides: pd.DataFrame, out=None) -> Path:
    d, classes = cfg["annotations"]["detector"], cfg["design_choices"]["detector_classes"]
    codes = {int(k): v for k, v in d["tiger_mask_codes"].items()}
    tables, inputs = [], [Path(d["matches"])]
    for s in slides.itertuples():
        coords, side, coords_path = slide_tiles(cfg, s.job_dir, s.slide)
        rois = read_asap(s.xml).get(d["tiger_roi_group"], [])
        t = label_roi_tiles(coords, side, rois, MaskReader(s.mask), codes, classes, s.factor)
        tables.append(t.assign(cohort="tiger", job_dir=job_rel(s.job_dir, cfg.output("trident")),
                               slide=s.slide, site=s.site))
        inputs += [s.xml, s.mask, coords_path]
    table = pd.concat(tables, ignore_index=True)[COLUMNS]
    return write_table(cfg, table, "tiger_tile_labels", inputs, {"step": "tiger_roi_tile_labels", "slides": len(slides)}, out)


def run_bulk(cfg, slide_ids=None, out=None) -> Path:
    d, tiger_dirs = cfg["annotations"]["detector"], cfg["cohorts"]["tiger"]
    tiger = pd.read_csv(cfg.output("manifests") / "tiger.tsv", sep="\t", dtype={"slide_id": str})
    bulk = tiger[tiger["subset"] == "wsibulk"]
    if slide_ids:
        bulk = bulk[bulk["slide_id"].isin(slide_ids)]
    jobs = _jobs(cfg, bulk)
    tables, inputs = [], []
    for r in bulk.itertuples():
        xml = Path(tiger_dirs["wsibulk_xml_dir"]) / f"{r.slide_id}.xml"
        coords, side, coords_path = slide_tiles(cfg, jobs[r.slide_id], r.slide_id)
        labels = bulk_labels(coords, side, read_asap(xml).get(d["tiger_bulk_group"], []))
        slide_type = SLIDE_TYPE[r.slide_id[-1]] if r.site == "JB" else None
        tables.append(pd.DataFrame({"cohort": "tiger", "job_dir": job_rel(jobs[r.slide_id], cfg.output("trident")),
                                    "slide": r.slide_id, "tile_index": np.arange(len(coords)), "label": labels,
                                    "source_class": d["tiger_bulk_group"], "site": r.site, "slide_type": slide_type}))
        inputs += [xml, coords_path]
    table = pd.concat(tables, ignore_index=True)[[*COLUMNS, "slide_type"]]
    return write_table(cfg, table, "tiger_bulk_tile_labels", inputs, {"step": "tiger_bulk_tile_labels", "slides": len(bulk)}, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["rois", "bulk"])
    parser.add_argument("--slides", nargs="*", help="only these TIGER slides (a check)")
    parser.add_argument("--out", help="output table (default: in paths.outputs.annotations)")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.part == "rois":
        slides = roi_slides(cfg)
        if args.slides:
            slides = slides[slides["xml"].map(lambda p: p.stem).isin(args.slides)]
        run_rois(cfg, slides, args.out)
    else:
        run_bulk(cfg, args.slides, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
