"""The cache audit, run after each encoder–cohort pair. It also checks the pilot features.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.features.cache_audit                          # the pilot set, six encoders
    uv run python -m aim1.features.cache_audit --slides <table>         # any slide table, e.g. a manifest
    uv run python -m aim1.features.cache_audit --encoders ctranspath    # only these encoders

For each slide that run_trident.py gives Trident, and each encoder, the features file
`<job dir>/<grid directory>/features_<encoder>/<slide>.h5` must:

- exist, with no Trident `.lock` beside it, and be readable;
- have one embedding for each row of the coordinates file `<grid directory>/patches/<slide>_patches.h5`;
- have the coordinates of that file, in the same order;
- have the embedding size of the encoder (`cache_audit.embedding_dim`) and the cache
  data type (`design_choices.cache_dtype`);
- have no NaN or Inf value;
- name the encoder, and the patch size and magnification of the encoder's grid.

A slide with no tiles passes with an empty features file.
A slide that run_trident.py skips (no pixel size) has no features and is not audited.

Output: `paths.outputs.qc`/cache_audit/<table stem>.tsv, one row for each slide and
encoder, with provenance. The exit status is 1 if any file fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

CHUNK_ROWS = 65536   # rows read at a time for the NaN and Inf check (about 670 MB for Virchow2)


def audit_features(features: Path, coords: Path, encoder: str, dim: int, grid: dict,
                   dtype: str = "float32", chunk_rows: int = CHUNK_ROWS) -> list[str]:
    """The problems of one features file, each as "<code>: <detail>". An empty list is a pass."""
    features, coords = Path(features), Path(coords)
    if not features.is_file():
        return ["missing: no features file"]
    if features.with_name(features.name + ".lock").exists():
        return ["unfinished: Trident still has a lock on the features file"]
    if not coords.is_file():
        return [f"no_coords: no coordinates file {coords.name}"]
    with h5py.File(coords) as c:
        locked = c["coords"][:]
    try:
        f = h5py.File(features)
    except OSError as e:
        return [f"unreadable: {e}"]
    with f:
        x, xy = f["features"], f["coords"]
        n = x.shape[0]
        problems = []
        if n != len(locked):
            problems.append(f"count: {n} embeddings, {len(locked)} coordinates")
        if not np.array_equal(xy[:], locked):
            problems.append("coords: the coordinates differ from the coordinates file")
        if n and (x.ndim != 2 or x.shape[1] != dim):
            problems.append(f"dim: shape {x.shape}, expected {dim} columns")
        if x.dtype != np.dtype(dtype):
            problems.append(f"dtype: {x.dtype}, expected {dtype}")
        bad = sum(int((~np.isfinite(x[i:i + chunk_rows])).any(axis=-1).sum()) for i in range(0, n, chunk_rows))
        if bad:
            problems.append(f"nonfinite: {bad} of {n} rows have NaN or Inf")
        if x.attrs.get("encoder") != encoder:
            problems.append(f"encoder: {x.attrs.get('encoder')}, expected {encoder}")
        made = (xy.attrs.get("patch_size"), xy.attrs.get("target_magnification"))
        if made[0] != grid["patch_size"] or made[1] != grid["mag"]:
            problems.append(f"grid: {made[0]} px at {made[1]}x, expected {grid['patch_size']} px at {grid['mag']}x")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", help="slide table with cohort, slide_id, path, mpp_x (default: the pilot set)")
    parser.add_argument("--encoders", nargs="*", help="only these encoders (default: every encoder of every grid)")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    parser.add_argument("--out", help="output table (default: <qc>/cache_audit/<table stem>.tsv)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    dims, dtype = cfg["cache_audit"]["embedding_dim"], cfg["design_choices"]["cache_dtype"]
    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    pairs = [(g, e) for g, v in t["grids"].items() for e in v["encoders"]
             if not args.encoders or e in args.encoders]
    unknown = set(args.encoders or ()) - {e for _, e in pairs}
    if unknown:
        parser.error(f"no grid has the encoder(s) {', '.join(sorted(unknown))}")

    rows, skipped = [], 0
    for job in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"]):
        skipped += len(job.skipped)
        for stem in job.stems:
            for grid, encoder in pairs:
                g = t["grids"][grid]
                grid_dir = job.job_dir / coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
                problems = audit_features(grid_dir / f"features_{encoder}" / f"{stem}.h5",
                                          grid_dir / "patches" / f"{stem}_patches.h5",
                                          encoder, dims[encoder], g, dtype)
                rows.append({"cohort": job.cohort, "job_dir": str(job.job_dir.relative_to(root)),
                             "slide": stem, "grid": grid, "encoder": encoder,
                             "passed": not problems, "problems": "; ".join(problems)})

    table = pd.DataFrame(rows, columns=["cohort", "job_dir", "slide", "grid", "encoder", "passed", "problems"])
    out = Path(args.out) if args.out else cfg.output("qc") / "cache_audit" / f"{slides_path.stem}.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=[slides_path], config_path=cfg.path,
                     extra={"trident_root": str(root), "encoders": [e for _, e in pairs]})
    summary = table.groupby(["cohort", "encoder"], sort=False)["passed"].agg(passed="sum", files="count")
    print(summary.to_string())
    failed = table[~table["passed"]]
    for r in failed.itertuples():
        print(f"FAIL {r.job_dir} {r.encoder} {r.slide}: {r.problems}")
    if skipped:
        print(f"{skipped} slides have no pixel size; run_trident.py skips them, so they are not audited")
    print(f"{len(table) - len(failed)} of {len(table)} files pass. Table: {out}")
    return 1 if len(failed) else 0


if __name__ == "__main__":
    sys.exit(main())
