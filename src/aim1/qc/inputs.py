"""Shared slide lists and output checks for the whole-slide measurements."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from aim1.provenance import provenance_path
from aim1.tiling.run_trident import job_subdirs, plan_jobs


def read_slides(cfg, paths=None, annotation_slides=None):
    """Attach the actual mask directories, including the annotation-only job."""
    paths = [Path(p) for p in paths] if paths else [cfg.output("manifests") / "pilot_set.tsv"]
    inputs = [*paths, *([Path(annotation_slides)] if annotation_slides else [])]
    tables = []
    for path in inputs:
        table = pd.read_csv(path, sep="\t", dtype={"slide_id": str})
        required = {"cohort", "slide_id", "path", "mpp_x"}
        if not required.issubset(table.columns) or table[list(required - {"mpp_x"})].isna().any().any():
            raise ValueError(f"Incomplete slide table: {path}")
        root = cfg.output("trident")
        before = cfg.output("qc") / "trident_before_artifacts"
        if annotation_slides and path == Path(annotation_slides):
            table["job_dir"] = str(Path(cfg["paths"]["work_root"]) / "trident/annotation_only")
            table["before_job_dir"] = str(before / "annotation_only")
        else:
            jobs = plan_jobs(table, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
            by_folder = {(j.cohort, j.wsi_dir): j.job_dir for j in jobs}
            table["job_dir"] = [str(by_folder[(r.cohort, Path(r.path).parent)]) for r in table.itertuples()]
            table["before_job_dir"] = [str(before / Path(p).relative_to(root)) for p in table["job_dir"]]
        tables.append(table)
    slides = pd.concat(tables, ignore_index=True)
    if slides.duplicated(["cohort", "slide_id"]).any():
        raise ValueError("Repeated cohort and slide_id in the input tables")
    return slides, inputs


def check_output(cfg, path):
    """Stop before measuring if an output would overwrite data or leave $D."""
    path = Path(path)
    if not path.resolve().is_relative_to(cfg.data_root.resolve()):
        raise ValueError(f"Output is not below $D: {path}")
    if path.exists() or provenance_path(path).exists():
        raise FileExistsError(f"Output exists: {path}. Use a new output version.")
    return path
