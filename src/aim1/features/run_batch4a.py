"""Extract, audit and pack the next pair of a batch.

Run with --out-dir <new directory below $D>, or add --dry-run to print the
commands without writing files or using a GPU. Each invocation finishes one pair.
Invoke it again with a new output directory for the next pair.
The configured order is enforced.
`--batch batch4b` runs the HEROHE batch (the default is batch4a). HEROHE has one job
directory for each release folder (Training and Test), so a pair has one cache for each.
`--gpu` overrides the GPU of the batch section; give more than one ID and Trident spreads the slides over them.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pandas as pd

from aim1.config import REPO_ROOT, load_config
from aim1.data.prepare_batch4a import filter_slides
from aim1.eagle.launch import require_idle_gpu
from aim1.versions import check_clone, sha256_file
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.tiling.run_trident import (REGISTRY_DIRS, REGISTRY_FILES, coords_args,
                                     coords_dir_name, job_subdirs, plan_jobs)


def job_names(cfg, cohort):
    """The job subdirectories of a cohort with one job for each release folder (HEROHE)."""
    dirs = cfg["cohorts"].get(cohort, {}).get("release_dirs", [])
    return [Path(d).name for d in dirs] or [None]


def pair_paths(cfg, pair):
    """The grid, the cache directory of each job, and the packed copy of a pair."""
    cohort, encoder = pair["cohort"], pair["encoder"]
    grids = cfg["trident"]["grids"]
    grid = next(g for g, values in grids.items() if encoder in values["encoders"])
    values = grids[grid]
    directory = coords_dir_name(values["mag"], values["patch_size"], cfg["trident"]["patching"]["overlap"])
    caches = [cfg.output("trident").joinpath(*[p for p in (cohort, name) if p]) / directory / f"features_{encoder}"
              for name in job_names(cfg, cohort)]
    packed = cfg.output("packed") / cohort / f"{encoder}.npy"
    return grid, caches, packed


def pair_done(packed, pair):
    """A pair is done when its packed copy, its index and a passing audit are on disk."""
    index = packed.with_name(f"{pair['encoder']}_index.tsv")
    if not packed.is_file() or not index.is_file():
        return False
    record = json.loads(provenance_path(packed).read_text())
    # pack_cache records the slide table and its audit(s). Recognize the
    # audit by its columns rather than assuming a particular filename.
    for p in record["inputs"]:
        if Path(p).suffix == ".tsv" and Path(p).is_file():
            columns = pd.read_csv(p, sep="\t", nrows=0).columns
            if {"passed", "encoder", "slide"}.issubset(columns):
                return True
    return False


def next_pair(cfg, section="batch4a"):
    """The first pair, in the configured order, that is not done."""
    for pair in cfg[section]["pairs"]:
        _, _, packed = pair_paths(cfg, pair)
        if not pair_done(packed, pair):
            return pair
    return None


def validate_inputs(cfg, pair, section="batch4a"):
    table = Path(cfg[section]["inputs"]) / f"{pair['cohort']}.tsv"
    record = json.loads(provenance_path(table).read_text())
    for source, expected in record["inputs"].items():
        if sha256_file(source) != expected:
            raise ValueError(f"Input source changed since preparation: {source}")
    manifest = cfg.output("manifests") / table.name
    exclusions = Path(cfg[section]["exclusions"])
    if not {str(manifest), str(exclusions)}.issubset(record["inputs"]):
        raise ValueError("Prepared table does not record the configured manifest and exclusions")
    original = pd.read_csv(manifest, sep="\t", dtype=str, keep_default_na=False)
    excluded = pd.read_csv(exclusions, dtype=str, keep_default_na=False)
    expected = filter_slides(original, excluded).reset_index(drop=True)
    prepared = pd.read_csv(table, sep="\t", dtype=str, keep_default_na=False)
    if not prepared.equals(expected):
        raise ValueError(f"Prepared table differs from the filtered manifest: {table}")
    slides = pd.read_csv(table, sep="\t", dtype={"slide_id": str})
    if slides.empty or set(slides.cohort) != {pair["cohort"]}:
        raise ValueError(f"Wrong or empty cohort table: {table}")
    if slides.duplicated(["cohort", "slide_id"]).any():
        raise ValueError(f"Duplicate slides: {table}")
    jobs = plan_jobs(slides, cfg.output("trident"), job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
    if len(jobs) != len(job_names(cfg, pair["cohort"])) or any(job.skipped for job in jobs):
        raise ValueError(f"{section} needs one job for each slide folder and a pixel size for every slide")
    grid, caches, packed = pair_paths(cfg, pair)
    if {job.job_dir / cache_dir_name(cfg, pair) for job in jobs} != set(caches):
        raise ValueError("The job directories do not match the cache directories")
    jobs = sorted(jobs, key=lambda j: j.job_dir)
    for job in jobs:
        cache = job.job_dir / cache_dir_name(cfg, pair)
        for path in (job.job_dir / "contours_geojson", cache.parent / "patches"):
            if not path.is_dir():
                raise FileNotFoundError(path)
        rows = slides[slides.path.map(lambda p: Path(p).parent == job.wsi_dir)]
        for row, stem in zip(rows.itertuples(), job.stems):
            for path in (Path(row.path), job.job_dir / "contours_geojson" / f"{stem}.geojson",
                         cache.parent / "patches" / f"{stem}_patches.h5"):
                if not path.is_file():
                    raise FileNotFoundError(path)
    check_output(cfg, packed)
    check_output(cfg, packed.with_name(f"{pair['encoder']}_index.tsv"))
    return table, jobs, grid, caches, packed


def cache_dir_name(cfg, pair):
    """`<coordinates directory>/features_<encoder>`, inside a job directory."""
    _, caches, _ = pair_paths(cfg, pair)
    return Path(caches[0].parent.name) / caches[0].name


def gpu_list(value):
    """The GPU IDs of a setting (one ID, or a list) or of the command line."""
    return [int(g) for g in ([value] if isinstance(value, int) else value)]


def slide_list(out, job):
    return out / f"slides_{job.job_dir.name}.csv"


def commands(cfg, pair, table, jobs, grid, out, section="batch4a", gpu=None):
    audit = out / "audit.tsv"
    extract = [[sys.executable, str(Path(cfg["trident"]["repo_dir"]) / "run_batch_of_slides.py"),
                "--job_dir", str(job.job_dir), "--wsi_dir", str(job.wsi_dir),
                "--custom_list_of_wsis", str(slide_list(out, job)),
                "--gpus", *map(str, gpu_list(cfg[section]["gpu"] if gpu is None else gpu)),
                "--task", "feat", *coords_args(cfg["trident"], grid),
                "--patch_encoder", pair["encoder"]] for job in jobs]
    audit_cmd = [sys.executable, "-m", "aim1.features.cache_audit", "--slides", str(table),
                 "--encoders", pair["encoder"], "--out", str(audit)]
    pack_cmd = [sys.executable, "-m", "aim1.features.pack_cache", "--slides", str(table),
                "--encoders", pair["encoder"], "--audit", str(audit)]
    return [*extract, audit_cmd, pack_cmd]


def run_commands(steps, environment):
    for command in steps:
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch", default="batch4a", choices=["batch4a", "batch4b"])
    parser.add_argument("--gpu", type=int, nargs="+", help="physical GPU IDs (default: the `gpu` of the batch section)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out_dir).resolve()
    settings = cfg[args.batch]
    gpu = gpu_list(settings["gpu"] if args.gpu is None else args.gpu)
    t = cfg["trident"]
    check_clone(Path(t["repo_dir"]), t["commit"], REGISTRY_FILES, ignore_filemode=True)
    for kind, paths in t["local_ckpts"].items():
        registry = json.loads((Path(t["repo_dir"]) / "trident" / REGISTRY_DIRS[kind] / "local_ckpts.json").read_text())
        if any(registry.get(name) != path for name, path in paths.items()):
            raise ValueError("Trident's local weight paths differ from the configuration")
    pair = next_pair(cfg, args.batch)
    if pair is None:
        print(f"All {args.batch} pairs are extracted, audited and packed.")
        return 0
    table, jobs, grid, caches, packed = validate_inputs(cfg, pair, args.batch)
    steps = commands(cfg, pair, table, jobs, grid, out, args.batch, gpu)
    print(f"Next pair: {pair['encoder']} on {pair['cohort']}; GPU {' '.join(map(str, gpu))}", flush=True)
    subprocess.run(["df", "-h", str(cfg.data_root)], check=True)
    if shutil.disk_usage(cfg.data_root).free < settings["reserve_bytes"] + settings["estimated_bytes"]:
        raise RuntimeError("Insufficient free disk space for the batch and reserve.")
    if args.dry_run:
        for command in steps:
            print(shlex.join(command))
        print("Dry run only. No files written. GPU availability is checked at launch.")
        return 0
    for g in gpu:
        require_idle_gpu(g)
    out.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        pd.DataFrame({"wsi": job.slides, "mpp": job.mpps}).to_csv(slide_list(out, job), index=False)
        write_provenance(slide_list(out, job), inputs=[table], config_path=cfg.path)
    extra = {"step": "batch_extract_audit_pack", **pair, "batch": args.batch, "gpu": gpu, "state": "started"}
    write_provenance(out, inputs=[table], config_path=cfg.path, extra=extra)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    # --gpus uses physical IDs; an inherited visibility mask would renumber them.
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        run_commands(steps, environment)
    except Exception:
        write_provenance(out, config_path=cfg.path, extra=extra | {"state": "failed"}, append=True)
        raise
    for cache in caches:
        write_provenance(cache, inputs=[table, out / "audit.tsv"], config_path=cfg.path,
                         extra={"step": "batch_extract", **pair, "trident_commit": t["commit"]}, append=True)
    write_provenance(out, config_path=cfg.path, extra=extra | {"state": "complete"}, append=True)
    print("PAIR COMPLETE. Outputs:", flush=True)
    print("  caches: " + "\n          ".join(map(str, caches)) + f"\n  audit: {out / 'audit.tsv'}\nPacked copy: {packed}", flush=True)
    print("Rerun this launcher with a new --out-dir for the next pair.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
