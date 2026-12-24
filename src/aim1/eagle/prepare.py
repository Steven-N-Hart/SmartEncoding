"""Prepare STAMP inputs in a new directory, without modifying raw slides.

Run in the isolated STAMP environment with --slides <TSV> --out <new directory>.
The table needs cohort, slide_id, patient_id and path. Input symlinks give STAMP
a writable place for its lock files, separate from the original slide directories.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import random

import pandas as pd

from aim1.config import load_config
from aim1.eagle.launch import below_data, prepared_inputs, require_idle_gpu
from aim1.versions import sha256_file
from aim1.provenance import write_provenance, provenance_path
from aim1.seeds import seed
from aim1.tiling.run_trident import given_mpp


@contextmanager
def configured_pixel_sizes(loading, missing_mpp, slides, rules):
    """Use the configured fallback only when STAMP cannot read a slide's pixel size.

    Patch the reader in this process, leaving STAMP's installed files untouched.
    STAMP reads metadata before its worker threads start reading image regions.
    """
    overrides = {Path(row.path).resolve(): given_mpp(rules, row.cohort, row.slide_id, None)
                 for row in slides.itertuples()}
    original = loading.get_slide_mpp

    def read_mpp(slide):
        try:
            return original(slide)
        except missing_mpp:
            path = Path(slide._filename).resolve()
            value = overrides.get(path)
            if value is None:
                raise
            print(f"Using configured pixel size for {path.stem}: {value} um/px", flush=True)
            return value

    loading.get_slide_mpp = read_mpp
    try:
        yield
    finally:
        loading.get_slide_mpp = original


def validate_slides(slides: pd.DataFrame) -> None:
    required = {"cohort", "slide_id", "patient_id", "path"}
    if slides.empty or not required.issubset(slides.columns):
        raise ValueError("Nonempty slide table needs cohort, slide_id, patient_id and path")
    if slides[list(required)].eq("").any().any():
        raise ValueError("Slide table has missing values")
    if slides.duplicated(["cohort", "slide_id"]).any():
        raise ValueError("Duplicate cohort/slide_id")
    stems = set()
    for row in slides.itertuples():
        path = Path(row.path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if row.slide_id != path.stem:
            raise ValueError(f"Slide ID must match the filename stem for STAMP: {row.slide_id}")
        if Path(row.cohort).name != row.cohort or row.cohort in (".", ".."):
            raise ValueError(f"Invalid cohort: {row.cohort}")
        key = (row.cohort, path.stem)
        if key in stems:
            raise ValueError(f"Duplicate STAMP output name: {key}")
        stems.add(key)


def stage_slides(slides: pd.DataFrame, out: Path) -> list[Path]:
    validate_slides(slides)
    out.mkdir(parents=True, exist_ok=False)
    tables = out / "tables/slide_tables"
    tables.mkdir(parents=True)
    paths = []
    for cohort, rows in slides.groupby("cohort", sort=True):
        directory = out / "slides" / cohort
        directory.mkdir(parents=True)
        for row in rows.itertuples():
            # Keep the name of the slide table (its stem is the slide ID). A MIRAX slide
            # also needs its folder of data files beside it, under the same stem.
            path = Path(row.path)
            (directory / path.name).symlink_to(path.resolve())
            companion = path.with_suffix("")
            if path.suffix == ".mrxs" and companion.is_dir():
                (directory / companion.name).symlink_to(companion.resolve())
        table = tables / f"slide_table_{cohort}.csv"
        pd.DataFrame({"PATIENT": rows.patient_id, "FILENAME": rows.slide_id + ".h5"}).to_csv(table, index=False)
        paths.append(table)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config()
    settings = cfg["eagle_run"]
    out = below_data(args.out, cfg.data_root)
    if out.exists() or provenance_path(out).exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    weights = Path(settings["ctranspath_weights"])
    if sha256_file(weights) != settings["ctranspath_sha256"]:
        raise ValueError("Original CTransPath checkpoint hash does not match")
    installed = json.loads(distribution("stamp").read_text("direct_url.json"))
    if installed.get("vcs_info", {}).get("commit_id") != settings["stamp_commit"]:
        raise ValueError("STAMP installation is not at the configured commit")
    slides = pd.read_csv(args.slides, sep="\t", dtype=str, keep_default_na=False)
    validate_slides(slides)
    require_idle_gpu(settings["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(settings["gpu"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from stamp.preprocessing.wsi_norm import preprocess
    from stamp.preprocessing.helpers import loading_slides
    from stamp.preprocessing.helpers.exceptions import MPPExtractionError
    torch.set_num_threads(settings["preprocess_cores"])
    tables = stage_slides(slides, out)
    extra = {"stamp_commit": settings["stamp_commit"], "state": "started",
             "mpp": settings["mpp"], "tile_size": settings["tile_size"],
             "normalization": False, "gpu": settings["gpu"],
             "pixel_size_overrides": cfg["pixel_size_overrides"]}
    write_provenance(out, inputs=[args.slides, weights], config_path=cfg.path, extra=extra)
    for table in tables:
        write_provenance(table, inputs=[args.slides], config_path=cfg.path)
    try:
        for cohort in sorted(slides.cohort.unique()):
            # The upstream shuffle controls processing order, not tile selection.
            random.seed(seed("eagle_stamp_order", cohort=cohort))
            with configured_pixel_sizes(loading_slides, MPPExtractionError,
                                        slides[slides.cohort == cohort], cfg["pixel_size_overrides"]):
                preprocess(output_dir=out / "tile_features/2mpp" / cohort / "ctranspath",
                           wsi_dir=out / "slides" / cohort, model_path=weights,
                           cache_dir=out / "cache/images" / cohort, norm=False, del_slide=False,
                           only_feature_extraction=False, cache=True,
                           cores=settings["preprocess_cores"],
                           target_microns=settings["mpp"] * settings["tile_size"],
                           patch_size=settings["tile_size"], device="cuda:0", feat_extractor="ctp")
        # Upstream can return successfully after skipping a slide, so audit all rows.
        cohorts = prepared_inputs(out, settings["tiles"])
        for cohort, info in cohorts.items():
            for path in info["inputs"]:
                if path.suffix == ".csv":
                    continue
                write_provenance(path, inputs=[args.slides, weights], config_path=cfg.path, extra=extra | {"state": "complete"})
            for image in (out / "cache/images" / cohort).glob("*/canny_slide.jpg"):
                write_provenance(image, inputs=[args.slides], config_path=cfg.path, extra=extra | {"state": "complete"})
    except Exception:
        write_provenance(out, config_path=cfg.path, extra=extra | {"state": "failed"}, append=True)
        raise
    write_provenance(out, config_path=cfg.path, extra=extra | {"state": "complete"}, append=True)
    print(f"Prepared {len(slides)} slides: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
