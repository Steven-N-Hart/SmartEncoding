"""A packed copy of each embedding cache, for fast training.

Run from the root of the repository, after `source configs/env.sh`, when the cache
audit of each encoder–cohort pair has passed:

    uv run python -m aim1.features.pack_cache --slides <table> --encoders <encoder> ... \\
        --audit <audit table> [<audit table> ...]

For each cohort of the slide table and each encoder, the embeddings of all slides go
into one array, `paths.outputs.packed`/<cohort>/<encoder>.npy (NumPy format; read it
with `np.load(path, mmap_mode="r")`, and do not load it into memory). The slides are in
the order of the Trident jobs, and the tiles of each slide in the order of its
coordinates file. The index `<encoder>_index.tsv` gives the rows [start, stop) of each
slide, named by its `slide_id` and its `job_dir` (HEROHE has the same file stem in Training and Test,
so the stem cannot name a slide). The data type stays the cache data type (`design_choices.cache_dtype`).

Only files whose rows in the audit tables all pass are packed. If a file failed or is
not in the tables, nothing is written. To make a packed copy again, delete it and run
this again.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

CHUNK_ROWS = 65536   # rows copied at a time (about 670 MB for Virchow2)


def reindex(index: pd.DataFrame, jobs: list, root: Path) -> pd.DataFrame:
    """The index with the slide_id of each slide in the `slide` column, for an index made by file stem."""
    name = {(str(j.job_dir.relative_to(root)), stem): sid for j in jobs for stem, sid in zip(j.stems, j.ids)}
    keys = list(zip(index["job_dir"], index["slide"].astype(str)))
    unknown = [k for k in keys if k not in name]
    if unknown:
        raise ValueError(f"{len(unknown)} slides of the index are not in the slide table, for example {unknown[0]}")
    out = index.copy()
    out["slide"] = [name[k] for k in keys]
    if out["slide"].duplicated().any():
        raise ValueError("two slides of the index have the same slide_id")
    return out


def audited(entries: list[tuple[str, str]], audit: pd.DataFrame, encoder: str) -> list[str]:
    """The problem of each (job_dir, slide) whose features file did not pass the audit."""
    passed = audit[audit["encoder"] == encoder].groupby(["job_dir", "slide"])["passed"].all().to_dict()
    problems = []
    for job_dir, slide in entries:
        if (job_dir, slide) not in passed:
            problems.append(f"{job_dir} {slide}: not in the audit tables")
        elif not passed[(job_dir, slide)]:
            problems.append(f"{job_dir} {slide}: failed the audit")
    return problems


def pack(files: list[tuple[str, str, Path]], dim: int, dtype: str, out: Path,
         chunk_rows: int = CHUNK_ROWS) -> pd.DataFrame:
    """Copy the features of (job_dir, slide, path) into one array; return the index of rows."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Packed copy exists: {out}. Delete it to make it again.")
    rows, start = [], 0
    for job_dir, slide, path in files:
        with h5py.File(path) as f:
            x = f["features"]
            if x.dtype != np.dtype(dtype):
                raise ValueError(f"{job_dir} {slide}: data type {x.dtype}, expected {dtype}")
            n = x.shape[0]
            if n and (x.ndim != 2 or x.shape[1] != dim):
                raise ValueError(f"{job_dir} {slide}: shape {x.shape}, expected {dim} columns")
        rows.append({"job_dir": job_dir, "slide": slide, "start": start, "stop": start + n})
        start += n
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".tmp")
    packed = np.lib.format.open_memmap(partial, mode="w+", dtype=np.dtype(dtype), shape=(start, dim))
    for row, (_, _, path) in zip(rows, files):
        with h5py.File(path) as f:
            x = f["features"]
            for i in range(0, row["stop"] - row["start"], chunk_rows):
                block = x[i:i + chunk_rows]
                packed[row["start"] + i:row["start"] + i + len(block)] = block
    packed.flush()
    del packed
    os.replace(partial, out)
    return pd.DataFrame(rows, columns=["job_dir", "slide", "start", "stop"])


def reindex_files(cfg, slides_path: Path, jobs: list, root: Path, encoders: list[str]) -> int:
    """Give the existing indexes of the cohorts of `jobs` the slide_id as the slide name."""
    for cohort in dict.fromkeys(j.cohort for j in jobs):
        for encoder in encoders:
            path = cfg.output("packed") / cohort / f"{encoder}_index.tsv"
            old = pd.read_csv(path, sep="\t", dtype={"slide": str})
            new = reindex(old, [j for j in jobs if j.cohort == cohort], root)
            keep = path.with_name(f"{encoder}_index_by_stem.tsv")
            if keep.exists():
                raise FileExistsError(f"{keep} exists: this index was changed already")
            os.replace(path, keep)
            if provenance_path(path).exists():
                os.replace(provenance_path(path), provenance_path(keep))
            new.to_csv(path, sep="\t", index=False)
            write_provenance(path, inputs=[slides_path, keep], config_path=cfg.path,
                             extra={"step": "pack_cache_reindex", "cohort": cohort, "encoder": encoder, "reindex": "slide_id"})
            print(f"{cohort} {encoder}: {len(new)} slides named by slide_id: {path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", required=True, help="slide table with cohort, slide_id, path, mpp_x")
    parser.add_argument("--encoders", nargs="+", required=True, help="the encoders to pack")
    parser.add_argument("--audit", nargs="+", default=[], help="audit tables (from cache_audit) of these files")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    parser.add_argument("--reindex", action="store_true",
                        help="rewrite the existing indexes with the slide_id of each slide (HEROHE, made by file stem); "
                             "the arrays stay as they are, the old index is kept as <encoder>_index_by_stem.tsv")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    dims, dtype = cfg["cache_audit"]["embedding_dim"], cfg["design_choices"]["cache_dtype"]
    grid_of = {e: g for g, v in t["grids"].items() for e in v["encoders"]}
    unknown = set(args.encoders) - set(grid_of)
    if unknown:
        parser.error(f"no grid has the encoder(s) {', '.join(sorted(unknown))}")
    slides_path, audit_paths = Path(args.slides), [Path(p) for p in args.audit]
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    if not audit_paths and not args.reindex:
        parser.error("--audit is required")
    audit = pd.concat([pd.read_csv(p, sep="\t", dtype={"slide": str}) for p in audit_paths], ignore_index=True) \
        if audit_paths else None
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    jobs = plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])

    if args.reindex:
        return reindex_files(cfg, slides_path, jobs, root, args.encoders)

    pairs, problems = [], []
    for cohort in dict.fromkeys(j.cohort for j in jobs):
        for encoder in args.encoders:
            g = t["grids"][grid_of[encoder]]
            grid_dir = coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
            entries = [(str(j.job_dir.relative_to(root)), stem, sid, j.job_dir / grid_dir / f"features_{encoder}" / f"{stem}.h5")
                       for j in jobs if j.cohort == cohort for stem, sid in zip(j.stems, j.ids)]
            files = [(job_dir, sid, path) for job_dir, _, sid, path in entries]
            problems += [f"{encoder} {p}" for p in audited([e[:2] for e in entries], audit, encoder)]
            out = cfg.output("packed") / cohort / f"{encoder}.npy"
            index_path = out.with_name(f"{encoder}_index.tsv")
            check_output(cfg, out)
            check_output(cfg, index_path)
            pairs.append((cohort, encoder, files, out, index_path))
    for p in problems:
        print(f"NOT AUDITED {p}")
    if problems:
        print(f"{len(problems)} files did not pass the audit. Nothing is packed.")
        return 1

    for cohort, encoder, files, out, index_path in pairs:
        index = pack(files, dims[encoder], dtype, out)
        index.insert(0, "cohort", cohort)
        index.to_csv(index_path, sep="\t", index=False)
        extra = {"step": "pack_cache", "cohort": cohort, "encoder": encoder, "array": str(out),
                 "rows": int(index["stop"].max() if len(index) else 0), "dim": dims[encoder], "dtype": dtype}
        for path in (out, index_path):
            write_provenance(path, inputs=[slides_path, *audit_paths], config_path=cfg.path, extra=extra)
        print(f"{cohort} {encoder}: {len(index)} slides, {extra['rows']} tiles: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
