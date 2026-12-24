"""Launch EAGLE on prepared STAMP inputs, selecting 25 tiles per slide.

The pinned model loaders are reused. Selection and averaging run independently
for each slide; patient IDs remain metadata.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.versions import check_clone, sha256_file
from aim1.provenance import provenance_path, write_provenance


def below_data(path: Path, root: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path must be below {root}: {path}")
    return path


def prepared_inputs(root: Path, tiles: int) -> dict:
    """Check all tables and inputs, because upstream silently skips missing files."""
    tables = sorted((root / "tables/slide_tables").glob("slide_table_*.csv"))
    if not tables:
        raise ValueError(f"No slide tables in {root / 'tables/slide_tables'}. "
                         "Prepare STAMP 2.0 um/px features and cached images first.")
    cohorts = {}
    for table in tables:
        cohort = table.stem.removeprefix("slide_table_")
        frame = pd.read_csv(table, dtype=str, keep_default_na=False)
        if frame.empty or not {"PATIENT", "FILENAME"}.issubset(frame.columns):
            raise ValueError(f"{table}: needs nonempty PATIENT and FILENAME columns")
        if frame[["PATIENT", "FILENAME"]].eq("").any().any():
            raise ValueError(f"{table}: missing PATIENT or FILENAME")
        if frame.FILENAME.duplicated().any():
            raise ValueError(f"{table}: duplicate slide filename")
        frame["PATIENT"] = frame.PATIENT.astype(str)
        counts = {}
        inputs = [table]
        for row in frame.itertuples():
            if "/" in row.PATIENT or row.PATIENT in (".", ".."):
                raise ValueError(f"Invalid PATIENT key: {row.PATIENT}")
            filename = str(row.FILENAME)
            if Path(filename).name != filename or Path(filename).suffix != ".h5":
                raise ValueError(f"Invalid feature filename: {filename}")
            features = (root / "tile_features/2mpp" / cohort / "ctranspath" /
                        "STAMP_raw_xiyuewang-ctranspath-7c998680" / filename)
            image = root / "cache/images" / cohort / Path(filename).stem / "slide.jpg"
            for path in (features, image):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing prepared STAMP input: {path}")
            with h5py.File(features, "r") as f:
                if "feats" not in f or "coords" not in f:
                    raise ValueError(f"{features}: needs STAMP feats and coords datasets")
                n = len(f["feats"])
                if f["feats"].ndim != 2 or f["coords"].shape != (n, 2):
                    raise ValueError(f"{features}: inconsistent features and coordinates")
            counts[Path(filename).stem] = n
            inputs.extend((features, image))
        if any(n < 1 for n in counts.values()):
            raise ValueError(f"{table}: at least one slide has no tiles")
        # A slide with fewer than `tiles` tiles keeps all of them.
        cohorts[cohort] = {"slides": set(counts), "counts": counts, "inputs": inputs,
                           "short": sorted(s for s, n in counts.items() if n < tiles)}
    return cohorts


def require_idle_gpu(gpu: int) -> None:
    subprocess.run(["nvidia-smi"], check=True)
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True).strip()
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True)
    if not uuid or any(line.split(",")[0].strip() == uuid for line in active.splitlines()):
        raise RuntimeError(f"GPU {gpu} is in use or could not be identified; no job started")


def validate_output(path: Path, slides: set[str] | dict[str, int], dimension: int, tiles: int) -> None:
    """`slides` is a set of names, or a dict from each name to its number of STAMP tiles. A slide has
    min(tiles, its tiles) selected tiles."""
    counts = slides if isinstance(slides, dict) else {s: tiles for s in slides}
    with h5py.File(path, "r") as f:
        if set(f.keys()) != set(counts):
            raise ValueError(f"Incomplete EAGLE output: {path}")
        for slide, n in counts.items():
            group = f[slide]
            want = min(tiles, n)
            vector = group["embedding"][:]
            if vector.shape != (dimension,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid embedding for {slide}: {path}")
            coords, indices = group["coords"][:], group["tile_indices"][:]
            if (coords.shape != (want, 2) or not np.isfinite(coords).all()
                    or (coords < 0).any() or indices.shape != (want,)
                    or len(np.unique(indices)) != want):
                raise ValueError(f"Invalid selected coordinates for {slide}: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path,
                        help="Prepared STAMP directory: tables/slide_tables, tile_features/2mpp, cache/images")
    parser.add_argument("--virchow-weights", type=Path,
                        help="Local Virchow2 state dict (default: configured shared cache file)")
    parser.add_argument("--out", type=Path, help="New run directory (default: eagle_run.output)")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without creating files or using a GPU")
    args = parser.parse_args(argv)
    cfg = load_config()
    settings = cfg["eagle_run"]
    inputs = below_data(args.inputs, cfg.data_root)
    out = below_data(args.out or Path(settings["output"]), cfg.data_root)
    if out.exists() or provenance_path(out).exists():
        raise FileExistsError(f"Refusing to overwrite {out}; choose a new version directory")
    if out.is_relative_to(inputs) or inputs.is_relative_to(out):
        raise ValueError("Input and output directories must be separate")
    repo = Path(cfg["eagle"]["repo_dir"])
    check_clone(repo, cfg["eagle"]["commit"], allowed_changes=("models/__pycache__/",),
                ignore_filemode=True)
    if inputs.is_relative_to(repo.resolve()):
        raise ValueError("Use study inputs below $W, not the bundled EAGLE demo")
    python = Path(settings["environment"]) / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"EAGLE environment is missing: {python}")
    cohorts = prepared_inputs(inputs, settings["tiles"])
    chief = Path(cfg["chief"]["weight_dir"]) / "CHIEF_pretraining.pth"
    if sha256_file(chief) != cfg["chief"]["sha256"][chief.name]:
        raise ValueError("CHIEF weights do not match the configured SHA-256")
    virchow = below_data(args.virchow_weights or Path(settings["virchow_weights"]), cfg.data_root)
    if not virchow.is_file():
        raise FileNotFoundError(f"Missing local Virchow2 weights: {virchow}; downloads are disabled")
    command = [str(python), "-m", "aim1.eagle.extract", "--device", "cuda:0"]
    print(f"Cohorts: {', '.join(cohorts)}; physical GPU: {settings['gpu']}; output: {out}", flush=True)
    print(f"Selecting {settings['tiles']} tiles independently per slide, or all tiles of a slide with fewer; "
          "retaining patient IDs as metadata.", flush=True)
    for cohort, info in cohorts.items():
        if info["short"]:
            print(f"{cohort}: {len(info['short'])} slides have fewer than {settings['tiles']} tiles and keep all of them",
                  flush=True)
    if args.dry_run:
        print("Input checks passed. No files created and no GPU processing started.")
        return 0
    require_idle_gpu(settings["gpu"])
    out.mkdir(parents=True, exist_ok=False)
    for name in ("tables", "tile_features", "cache"):
        (out / name).symlink_to(inputs / name, target_is_directory=True)
    weights = out / "model_weights"
    weights.mkdir()
    (weights / chief.name).symlink_to(chief)
    (weights / "Virchow2_pretraining.pth").symlink_to(virchow)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(settings["gpu"]),
                       HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    sources = [chief, virchow, *(p for c in cohorts.values() for p in c["inputs"])]
    extra = {"eagle_commit": cfg["eagle"]["commit"], "gpu": settings["gpu"],
             "state": "started", "selection_unit": "slide", "coordinate_export": True,
             "cache_orientation": settings["cache_orientation"]}
    write_provenance(out, inputs=sources, config_path=cfg.path, command=command, extra=extra)
    try:
        # Hashing the inputs can take time; check again immediately before launch.
        require_idle_gpu(settings["gpu"])
        subprocess.run(command, cwd=out, env=environment, check=True)
        for cohort, info in cohorts.items():
            result = out / "output/features/2mpp/eagle" / f"{cohort}.h5"
            validate_output(result, info["counts"], settings["embedding_dim"], settings["tiles"])
            write_provenance(result, inputs=[chief, virchow, *info["inputs"]], config_path=cfg.path,
                             command=command, extra={"eagle_commit": cfg["eagle"]["commit"]})
    except Exception:
        write_provenance(out, config_path=cfg.path, command=command,
                         extra=extra | {"state": "failed"}, append=True)
        raise
    write_provenance(out, config_path=cfg.path, command=command,
                     extra=extra | {"state": "embeddings complete"}, append=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
