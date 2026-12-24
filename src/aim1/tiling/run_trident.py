"""Run Trident segmentation and the patch coordinates of the four grids.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.tiling.run_trident              # the pilot set
    uv run python -m aim1.tiling.run_trident --dry-run    # print the commands only
    uv run python -m aim1.tiling.run_trident --gpus 1     # GPU 1 only (default: trident.gpus)
    uv run python -m aim1.tiling.run_trident --features   # also the six encoders
    uv run python -m aim1.tiling.run_trident --features --split-gpus   # one encoder on each GPU at a time

Every option value comes from configs/aim1.yaml (`trident`). The script:

1. stops if the Trident clone is not at `trident.commit`, or if any file other
   than the `local_ckpts.json` registries is changed;
2. writes the local weight paths (`trident.local_ckpts`) into those registries,
   so the segmenters load from the shared cache;
3. makes one Trident job directory for each cohort, below `paths.outputs.trident`,
   so all grids of a slide use the same tissue mask. HEROHE has one for
   each release folder (`herohe/Training`, `herohe/Test`), because the folders reuse
   slide numbers, and TIGER one for each subset (`tiger/wsirois`, `tiger/wsibulk`);
4. stops if the job directory was made with other option values (`aim1_options.json`):
   Trident skips a slide whose output exists, so a re-run with new options would
   keep the old outputs. Use a new version directory instead;
5. runs segmentation, then the coordinates of each grid;
6. with `--before-artifacts`, also runs segmentation without artifact removal, in
   `paths.outputs.qc`/trident_before_artifacts/. Trident writes the result of artifact
   removal over the tissue contour, so this second mask is needed for the masked
   area. It keeps holes, as Trident's artifact pass does.

With `--features`, each grid also runs its encoders (`trident.grids.<grid>.encoders`)
as `--task feat`, so the features are in
`<job dir>/<grid directory>/features_<encoder>/<slide>.h5`. Trident skips a slide that has
a features file, so existing features are kept.

With `--slide-encoders care`, Trident's CARE slide encoder runs after the patch features,
on the grid of its patch encoder (CONCH v1.5, G256h), and writes
`<job dir>/<grid directory>/slide_features_care/<slide>.h5`.

A slide whose file has no pixel size gets the value in `pixel_size_overrides`, in
the `mpp` column of Trident's slide list. A pixel size in the file is never
replaced. A slide with no pixel size from either source is skipped and listed. A slide that has an
output and a Trident `.lock` file beside it is not done. Trident skips slides that
are done, so you can run the script again after a failure.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from queue import Empty, Queue
from threading import Thread
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.versions import check_clone
from aim1.provenance import write_provenance

REGISTRY_DIRS = {"seg": "segmentation_models", "patch": "patch_encoder_models", "slide": "slide_encoder_models"}
REGISTRY_FILES = tuple(f"trident/{d}/local_ckpts.json" for d in REGISTRY_DIRS.values())
NO_MPP = "no pixel size in the slide file"


# --- Command arguments -------------------------------------------------------

def coords_dir_name(mag: float, patch_size: int, overlap: int) -> str:
    """The coordinates directory that Trident names for a grid."""
    return f"{float(mag):g}x_{patch_size}px_{overlap}px_overlap"


def seg_args(t: dict, **overrides: bool) -> list[str]:
    s = dict(t["segmentation"], **overrides)
    args = ["--segmenter", s["segmenter"], "--seg_conf_thresh", str(s["seg_conf_thresh"]),
            "--seg_batch_size", str(s["seg_batch_size"])]
    args += [f"--{flag}" for flag in ("remove_holes", "remove_artifacts", "remove_penmarks") if s[flag]]
    return args


def before_artifacts_seg_args(t: dict) -> list[str]:
    """HEST only. Holes stay out of the tissue, as in Trident's artifact pass
    (holes_are_tissue=False), so the difference of the two masks is the artifacts."""
    return seg_args(t, remove_artifacts=False, remove_penmarks=False, remove_holes=True)


def coords_args(t: dict, grid: str) -> list[str]:
    g, p = t["grids"][grid], t["patching"]
    return ["--mag", f"{float(g['mag']):g}", "--patch_size", str(g["patch_size"]),
            "--overlap", str(p["overlap"]), "--min_tissue_proportion", str(p["min_tissue_proportion"])]


# --- The pinned clone --------------------------------------------------------

def write_local_ckpts(repo: Path, local_ckpts: dict[str, dict[str, str]]) -> None:
    for kind, paths in local_ckpts.items():
        registry_path = Path(repo) / "trident" / REGISTRY_DIRS[kind] / "local_ckpts.json"
        registry = json.loads(registry_path.read_text())
        for name in paths:
            if name not in registry:
                raise KeyError(f"{name} is not a model in {registry_path}")
        if any(registry[name] != path for name, path in paths.items()):
            # A Trident job that is running may read the file, so write it only to change it.
            registry_path.write_text(json.dumps(registry | paths, indent=4) + "\n")


# --- Jobs --------------------------------------------------------------------

def given_mpp(rules: list[dict], cohort: str, slide_id: str, file_mpp) -> float | None:
    """The pixel size to give Trident for a slide whose file has none, or None."""
    if file_mpp is not None and not pd.isna(file_mpp):
        return None
    for rule in rules:
        if rule["cohort"] == cohort and (rule["slides"] == "all" or slide_id in rule["slides"]):
            return float(rule["mpp"])
    return None


@dataclass
class Job:
    cohort: str
    job_dir: Path
    wsi_dir: Path
    slides: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)   # the slide_id of each slide: not its stem on HEROHE
    mpps: list[float | None] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


def job_subdirs(cohorts: dict) -> dict[Path, str]:
    """Slide folders that need their own job directory inside the cohort's."""
    subdirs = {Path(d): Path(d).name for d in cohorts.get("herohe", {}).get("release_dirs", [])}
    tiger = cohorts.get("tiger", {})
    for subset in ("wsirois", "wsibulk"):
        if f"{subset}_dir" in tiger:
            subdirs[Path(tiger[f"{subset}_dir"])] = subset
    return subdirs


def plan_jobs(slides: pd.DataFrame, root: Path, subdirs: dict[Path, str], mpp_rules: list[dict] = ()) -> list[Job]:
    """One job for each slide folder. The job directory depends only on the folder,
    never on which other slides are in the list."""
    jobs = []
    for cohort, rows in slides.groupby("cohort", sort=False):
        parents = sorted({Path(p).parent for p in rows["path"]})
        unknown = [p for p in parents if p not in subdirs]
        if len(unknown) > 1:
            raise ValueError(f"{cohort}: slides are in {len(unknown)} folders that have no job "
                             f"subdirectory ({', '.join(map(str, unknown))}). Add them to job_subdirs().")
        for parent in parents:
            job_dir = root / cohort / subdirs[parent] if parent in subdirs else root / cohort
            job = Job(cohort, job_dir, parent)
            for r in rows[rows["path"].map(lambda p: Path(p).parent == parent)].itertuples():
                given = given_mpp(mpp_rules, cohort, r.slide_id, r.mpp_x)
                if pd.isna(r.mpp_x) and given is None:
                    job.skipped.append((r.slide_id, NO_MPP))
                    continue
                job.slides.append(Path(r.path).name)
                job.stems.append(Path(r.path).stem)
                job.ids.append(r.slide_id)
                job.mpps.append(given)
            jobs.append(job)
    return jobs


def check_options_stamp(job_dir: Path, stamp: dict) -> None:
    """Stop if the job directory was made with other options. New grids can be added."""
    path = Path(job_dir) / "aim1_options.json"
    if path.is_file():
        old = json.loads(path.read_text())
        for key in ("trident_commit", "seg"):
            if old.get(key) != stamp.get(key):
                raise RuntimeError(
                    f"{job_dir} was made with {key} = {old.get(key)}, not {stamp.get(key)}. "
                    "Trident would keep the old outputs. Use a new version directory.")
        for grid, args in stamp.get("grids", {}).items():
            if grid in old.get("grids", {}) and old["grids"][grid] != args:
                raise RuntimeError(
                    f"{job_dir}: grid {grid} was made with {old['grids'][grid]}, not {args}. "
                    "Use a new version directory.")
        stamp = dict(stamp, grids={**old.get("grids", {}), **stamp.get("grids", {})})
    Path(job_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamp, indent=2) + "\n")


def _done(output: Path) -> bool:
    """An output is done when it exists and Trident has no lock on it."""
    return output.is_file() and not output.with_name(output.name + ".lock").exists()


def slide_encoder_grid(t: dict, slide_encoder: str, to_patch: dict[str, str]) -> str:
    """The grid whose patch features a Trident slide encoder reads (`to_patch`: Trident's
    slide_to_patch_encoder_name)."""
    patch = to_patch[slide_encoder]
    grids = [g for g, v in t["grids"].items() if patch in v["encoders"]]
    if len(grids) != 1:
        raise ValueError(f"{slide_encoder} reads {patch} features, and {len(grids)} grids have {patch}")
    return grids[0]


def feature_columns(t: dict, grids: list[str]) -> dict[str, tuple[str, str]]:
    """Column name -> (grid, encoder) for every encoder of the chosen grids."""
    return {f"{g}:{e}": (g, e) for g in grids for e in t["grids"][g]["encoders"]}


def job_status(job_dir: Path, stems: list[str], grid_dirs: dict[str, str],
               features: dict[str, tuple[str, str]] = {}) -> pd.DataFrame:
    rows = []
    for stem in stems:
        seg_done = ((job_dir / "contours_geojson" / f"{stem}.geojson").is_file()
                    and not (job_dir / "contours" / f"{stem}.jpg.lock").exists())
        row = {"stem": stem, "segmentation": seg_done}
        for grid, d in grid_dirs.items():
            row[grid] = _done(job_dir / d / "patches" / f"{stem}_patches.h5")
        for col, (grid, encoder) in features.items():
            row[col] = _done(job_dir / grid_dirs[grid] / f"features_{encoder}" / f"{stem}.h5")
        rows.append(row)
    return pd.DataFrame(rows, columns=["stem", "segmentation", *grid_dirs, *features])


# --- Main --------------------------------------------------------------------

def _run(cmd: list[str], log: Path, dry_run: bool) -> int:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=log.parent).returncode


def with_gpu(cmd: list[str], gpu: int) -> list[str]:
    """The command with `--gpus` set to one GPU."""
    i = cmd.index("--gpus")
    j = i + 1
    while j < len(cmd) and not cmd[j].startswith("--"):
        j += 1
    return cmd[:i] + ["--gpus", str(gpu)] + cmd[j:]


def run_lanes(jobs: list[tuple[list[str], Path]], gpus: list[int], dry_run: bool) -> list[tuple[Path, int]]:
    """Run each (command, log) on one GPU. Every GPU has a lane that takes the next
    command when it is free, so no GPU waits for the slowest slide of another."""
    queue: Queue = Queue()
    for item in jobs:
        queue.put(item)
    results: list[tuple[Path, int]] = []

    def lane(gpu: int) -> None:
        while True:
            try:
                cmd, log = queue.get_nowait()
            except Empty:
                return
            results.append((log, _run(with_gpu(cmd, gpu), log, dry_run)))

    threads = [Thread(target=lane, args=(g,)) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", help="slide table with cohort, slide_id, path, mpp_x (default: the pilot set)")
    parser.add_argument("--cohorts", nargs="*", help="run only these cohorts")
    parser.add_argument("--grids", nargs="*", help="run only these grids (default: all four)")
    parser.add_argument("--features", action="store_true",
                        help="after the coordinates, run each grid's encoders")
    parser.add_argument("--split-gpus", action="store_true",
                        help="with --features: run each encoder on one GPU, all GPUs at the same time, "
                             "instead of splitting the slides of one encoder over the GPUs. "
                             "No GPU waits for the slowest slide of another. Segmentation and "
                             "coordinates still use all GPUs together")
    parser.add_argument("--encoders", nargs="*", help="with --features: only these encoders")
    parser.add_argument("--slide-encoders", nargs="*", default=[],
                        help="after the patch features, run these Trident slide encoders on the "
                             "grid of their patch encoder")
    parser.add_argument("--before-artifacts", action="store_true",
                        help="also segment without artifact removal, to measure the masked area")
    parser.add_argument("--job-dir", help="exact job directory for a single slide folder, below $D")
    parser.add_argument("--before-job-dir", help="exact directory for its mask before artifact removal, below $D")
    parser.add_argument("--gpus", nargs="+", type=int,
                        help="GPUs to use (default: trident.gpus). The outputs do not depend on them, "
                             "so this is not a Trident option")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config()
    t = cfg["trident"]
    repo = Path(t["repo_dir"])
    # The shared clone gets permission repairs, so a changed executable bit is not a code change.
    check_clone(repo, t["commit"], REGISTRY_FILES, ignore_filemode=True)
    if not args.dry_run:
        write_local_ckpts(repo, t["local_ckpts"])
        check_clone(repo, t["commit"], REGISTRY_FILES, ignore_filemode=True)

    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    if args.cohorts:
        slides = slides[slides["cohort"].isin(args.cohorts)]
    grids = args.grids or list(t["grids"])
    grid_dirs = {g: coords_dir_name(t["grids"][g]["mag"], t["grids"][g]["patch_size"], t["patching"]["overlap"])
                 for g in grids}
    features = {}
    if args.features:
        features = {c: ge for c, ge in feature_columns(t, grids).items()
                    if not args.encoders or ge[1] in args.encoders}
    slide_feats = []
    if args.slide_encoders:
        from trident.slide_encoder_models.load import slide_to_patch_encoder_name   # imports torch
        slide_feats = [(slide_encoder_grid(t, s, slide_to_patch_encoder_name), s) for s in args.slide_encoders]
    root = cfg.output("trident")
    before_root = cfg.output("qc") / "trident_before_artifacts"
    for path in [Path(p) for p in (args.job_dir, args.before_job_dir) if p]:
        if not path.resolve().is_relative_to(cfg.data_root.resolve()):
            raise ValueError(f"Job directory is not below $D: {path}")
    if args.job_dir and args.before_artifacts and not args.before_job_dir:
        raise ValueError("With --job-dir and --before-artifacts, give --before-job-dir")
    script = str(repo / "run_batch_of_slides.py")
    common = ["--gpus", *map(str, args.gpus or t["gpus"])] + (["--skip_errors"] if t["skip_errors"] else [])

    status, failures = [], 0
    mpp_rules = cfg["pixel_size_overrides"]
    planned = []
    jobs = plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), mpp_rules)
    if args.job_dir:
        if len(jobs) != 1:
            raise ValueError("--job-dir requires exactly one slide folder")
        jobs[0].job_dir = Path(args.job_dir)
    for job in jobs:
        for slide_id, reason in job.skipped:
            status.append({"cohort": job.cohort, "job_dir": str(job.job_dir), "stem": slide_id, "skipped": reason})
        if not job.slides:
            continue
        slide_list = job.job_dir / "slide_lists" / f"{slides_path.stem}.csv"
        if not args.dry_run:
            check_options_stamp(job.job_dir, {"trident_commit": t["commit"], "seg": seg_args(t),
                                              "grids": {g: coords_args(t, g) for g in grids}})
            slide_list.parent.mkdir(parents=True, exist_ok=True)
            # Trident reads the pixel size from the file when the mpp cell is empty.
            pd.DataFrame({"wsi": job.slides, "mpp": job.mpps}).to_csv(slide_list, index=False)
        base = [sys.executable, script, "--job_dir", str(job.job_dir), "--wsi_dir", str(job.wsi_dir),
                "--custom_list_of_wsis", str(slide_list), *common]

        commands = [(base + ["--task", "seg", *seg_args(t)], "seg")]
        commands += [(base + ["--task", "coords", *coords_args(t, g)], f"coords_{g}") for g in grids]
        feat_commands = [(base + ["--task", "feat", *coords_args(t, grid), "--patch_encoder", encoder],
                          f"feat_{grid}_{encoder}") for grid, encoder in features.values()]
        slide_commands = [(base + ["--task", "feat", *coords_args(t, grid), "--slide_encoder", s],
                           f"slide_feat_{grid}_{s}") for grid, s in slide_feats]
        if not args.split_gpus:
            commands += feat_commands
            feat_commands = []
        if args.before_artifacts:
            before = Path(args.before_job_dir) if args.before_job_dir else before_root / job.job_dir.relative_to(root)
            if not args.dry_run:
                check_options_stamp(before, {"trident_commit": t["commit"], "seg": before_artifacts_seg_args(t)})
            cmd = list(base)
            cmd[cmd.index("--job_dir") + 1] = str(before)
            commands.append((cmd + ["--task", "seg", *before_artifacts_seg_args(t)], "seg_before_artifacts"))

        for cmd, name in commands:
            code = _run(cmd, job.job_dir / "logs" / f"{name}.log", args.dry_run)
            if code != 0:
                failures += 1
                print(f"FAILED ({code}): {job.cohort} {name}; see {job.job_dir / 'logs' / (name + '.log')}", flush=True)
        planned.append((job, slide_list, commands + feat_commands + slide_commands, feat_commands, slide_commands))

    # With --split-gpus: the encoders of every job, one lane for each GPU.
    if args.split_gpus:
        lane_jobs = [(cmd, job.job_dir / "logs" / f"{name}.log")
                     for job, _, _, feats, _ in planned for cmd, name in feats]
        for log, code in run_lanes(lane_jobs, args.gpus or t["gpus"], args.dry_run):
            if code != 0:
                failures += 1
                print(f"FAILED ({code}): see {log}", flush=True)

    # Slide encoders read the patch features, so they run after them.
    for job, _, _, _, slide_cmds in planned:
        for cmd, name in slide_cmds:
            code = _run(cmd, job.job_dir / "logs" / f"{name}.log", args.dry_run)
            if code != 0:
                failures += 1
                print(f"FAILED ({code}): {job.cohort} {name}; see {job.job_dir / 'logs' / (name + '.log')}", flush=True)

    for job, slide_list, commands, _, _ in planned:
        if args.dry_run:
            continue

        done = job_status(job.job_dir, job.stems, grid_dirs, features)
        done.insert(1, "mpp_given", ["" if m is None else m for m in job.mpps])
        done.insert(0, "job_dir", str(job.job_dir))
        done.insert(0, "cohort", job.cohort)
        status.extend(done.assign(skipped="").to_dict("records"))
        write_provenance(job.job_dir, inputs=[slide_list], config_path=cfg.path, append=True,
                         extra={"trident_commit": t["commit"], "local_ckpts": t["local_ckpts"],
                                "commands": [c for c, _ in commands]})

    if args.dry_run:
        return 0
    qc = cfg.output("qc")
    qc.mkdir(parents=True, exist_ok=True)
    out = qc / f"{slides_path.stem}_trident_status.tsv"
    table = pd.DataFrame(status)
    table.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=[slides_path], config_path=cfg.path)
    done_cols = ["segmentation", *grids, *features]
    ran = table[table["skipped"] == ""] if len(table) else table
    complete = int(ran[done_cols].astype(bool).all(axis=1).sum()) if len(ran) else 0
    incomplete = len(ran) - complete
    print(f"{complete} slides complete on every grid; {incomplete} incomplete; "
          f"{int((table['skipped'] != '').sum())} skipped; {failures} failed commands. Status: {out}")
    return 1 if failures or incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
