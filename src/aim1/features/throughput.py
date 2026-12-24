"""The throughput of each encoder (Supplementary Table 2).

Run from the root of the repository, after `source configs/env.sh`, when the pilot features are extracted:

    uv run python -m aim1.features.throughput

Throughput. The pilot run (`run_trident.py --features --split-gpus`) uses the setting of
the full extraction: Trident's feature extraction, one encoder on each GPU, both GPUs at
the same time. Its logs give the time of each slide, so this script measures the
throughput from them and needs no GPU.
Trident's progress bar names the slide in its postfix from the start of the slide, and its
count goes up when the slide is done; the time between the two is the time of the slide:
reading, encoding and writing. The encoder loads before the bar starts. The bar shows whole
seconds. The segmentation logs work the same way, with one bar for each GPU in one log.
`--seg-root` names the job directories that hold the segmentation logs (`seg.log`,
`seg_before_artifacts.log`).

Bytes per tile: the size of each features file over its number of tiles.

Outputs, in `paths.outputs.qc`, with provenance:
- throughput_slides.tsv: one row for each slide and step (an encoder or a segmentation);
- throughput.tsv: one row for each step, over all pilot slides and for each cohort.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import h5py
import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

FEATURE_NAME = re.compile(r"^Extracting features from (.+)$")
SEG_NAME = re.compile(r"^Segmenting <name=(.+)>$")
BAR = re.compile(r"(\d+)/(\d+) \[(\d+(?::\d+)+)<[^,\]]*, [^,\]]*(?:, ([^\]]*))?\]")
SEG_LOGS = {"seg": "seg.log", "seg_before_artifacts": "seg_before_artifacts.log"}
GPUS = re.compile(r"--gpus ([\d ]+)")


# --- Log parsing -------------------------------------------------------------

def elapsed_seconds(s: str) -> float:
    """A tqdm time, MM:SS or H:MM:SS, in seconds."""
    total = 0
    for part in s.split(":"):
        total = 60 * total + int(part)
    return float(total)


def parse_progress(text: str) -> list[tuple[int, int, float, str]]:
    """(count, total, elapsed seconds, postfix) of each tqdm bar in a log, in order."""
    return [(int(m[1]), int(m[2]), elapsed_seconds(m[3]), m[4] or "")
            for line in re.split(r"[\r\n]", text) for m in [BAR.search(line)] if m]


def slide_seconds(text: str, name: re.Pattern) -> dict[str, float]:
    """The seconds of each slide: from the first bar that names it to the first bar that
    names it with the count one higher. Each GPU has its own bar and clock, and a slide
    is on one GPU only. A run starts at a `$ ` line; a later run replaces an earlier time."""
    seconds: dict[str, float] = {}
    for run in re.split(r"^\$ .*$", text, flags=re.M):
        start: dict[str, tuple[int, float]] = {}
        done: dict[str, float] = {}
        for n, _, t, postfix in parse_progress(run):
            m = name.match(postfix)
            if not m:
                continue
            slide = m[1]
            if slide not in start:
                start[slide] = (n, t)
            elif slide not in done and n == start[slide][0] + 1:
                done[slide] = t - start[slide][1]
        seconds.update(done)
    return seconds


def log_gpus(text: str) -> str:
    """The `--gpus` value of the last command in a log."""
    found = GPUS.findall(text)
    return found[-1].strip() if found else ""


# --- Throughput --------------------------------------------------------------

def summarize(slides: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Tiles per second and bytes per tile over the slides of each group."""
    g = slides.groupby(by, sort=False)
    s = g.agg(slides=("seconds", "size"), tiles=("n_tiles", "sum"), seconds=("seconds", "sum"),
              bytes=("bytes", "sum")).reset_index()
    s["tiles_per_s"] = s["tiles"] / s["seconds"]
    s["seconds_per_slide"] = s["seconds"] / s["slides"]
    s["bytes_per_tile"] = s["bytes"] / s["tiles"]
    return s


def feature_rows(job, grids: dict, overlap: int) -> list[dict]:
    """One row for each slide and encoder of a pilot job: tiles, seconds and file size."""
    stem_of = {**dict(zip(job.slides, job.stems)), **{s: s for s in job.stems}}
    rows = []
    for grid, g in grids.items():
        grid_dir = job.job_dir / coords_dir_name(g["mag"], g["patch_size"], overlap)
        for encoder in g["encoders"]:
            log = job.job_dir / "logs" / f"feat_{grid}_{encoder}.log"
            if not log.is_file():
                continue
            text = log.read_text(errors="replace")
            seconds = {stem_of.get(k, k): v for k, v in slide_seconds(text, FEATURE_NAME).items()}
            for stem in job.stems:
                h5 = grid_dir / f"features_{encoder}" / f"{stem}.h5"
                if stem not in seconds or not h5.is_file():
                    continue
                with h5py.File(h5) as f:
                    n = f["features"].shape[0]
                rows.append({"cohort": job.cohort, "stem": stem, "step": encoder, "grid": grid,
                             "n_tiles": n, "seconds": seconds[stem], "bytes": h5.stat().st_size,
                             "gpus": log_gpus(text), "log": str(log)})
    return rows


def seg_rows(job, trident_root: Path, seg_root: Path) -> list[dict]:
    """One row for each slide and segmentation of a job, from the logs below seg_root."""
    rows = []
    for step, name in SEG_LOGS.items():
        log = seg_root / job.job_dir.relative_to(trident_root) / "logs" / name
        if not log.is_file():
            continue
        text = log.read_text(errors="replace")
        seconds = slide_seconds(text, SEG_NAME)
        rows += [{"cohort": job.cohort, "stem": s, "step": step, "grid": "", "n_tiles": 0,
                  "seconds": seconds[s], "bytes": 0, "gpus": log_gpus(text), "log": str(log)}
                 for s in job.stems if s in seconds]
    return rows


# --- Main --------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", nargs="*", help="pilot slide tables (default: the pilot set and the TIGER pilot)")
    parser.add_argument("--trident-root", help="the Trident outputs of the pilot features (default: paths.outputs.trident)")
    parser.add_argument("--seg-root", help="job directories with the segmentation logs (default: --trident-root)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    manifests, qc = cfg.output("manifests"), cfg.output("qc")
    slide_tables = [Path(p) for p in args.slides] if args.slides else \
        [manifests / "pilot_set.tsv", manifests / "tiger_pilot.tsv"]
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    seg_root = Path(args.seg_root) if args.seg_root else root

    rows = []
    for table in slide_tables:
        slides = pd.read_csv(table, sep="\t", dtype={"slide_id": str})
        for job in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"]):
            rows += feature_rows(job, t["grids"], t["patching"]["overlap"])
            rows += seg_rows(job, root, seg_root)
    per_slide = pd.DataFrame(rows)
    qc.mkdir(parents=True, exist_ok=True)
    out_slides = qc / "throughput_slides.tsv"
    per_slide.to_csv(out_slides, sep="\t", index=False, float_format="%.6g")

    feats = per_slide[~per_slide["step"].isin(list(SEG_LOGS))]
    pooled = summarize(feats, ["step"]).rename(columns={"step": "encoder"})
    by_cohort = summarize(feats, ["cohort", "step"]).rename(columns={"step": "encoder"})
    seg = per_slide[per_slide["step"].isin(list(SEG_LOGS))]
    seg_summary = seg.groupby(["cohort", "step"], sort=False)["seconds"].agg(["size", "sum"]).reset_index() \
        .rename(columns={"size": "slides", "sum": "seconds"})
    seg_summary["seconds_per_slide"] = seg_summary["seconds"] / seg_summary["slides"]
    throughput = pd.concat([pooled.assign(cohort="all"), by_cohort,
                            seg_summary.rename(columns={"step": "encoder"})], ignore_index=True)
    throughput = throughput[["cohort", "encoder", "slides", "tiles", "seconds", "tiles_per_s",
                             "seconds_per_slide", "bytes", "bytes_per_tile"]]
    out = qc / "throughput.tsv"
    throughput.to_csv(out, sep="\t", index=False, float_format="%.6g")

    for path, inputs in ((out_slides, slide_tables), (out, [out_slides])):
        write_provenance(path, inputs=inputs, config_path=cfg.path,
                         extra={"trident_root": str(root), "seg_root": str(seg_root)})

    print(pooled[["encoder", "slides", "tiles", "tiles_per_s", "bytes_per_tile"]].to_string(index=False))
    print(f"Tables: {out_slides}, {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
