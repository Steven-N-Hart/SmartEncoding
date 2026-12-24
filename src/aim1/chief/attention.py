"""CHIEF attention for arm A5, EAGLE's tile selector.

Run from the root of the repository, after `source configs/env.sh`, when the CTransPath-CHIEF
features of the slides are cached:

    uv run python -m aim1.chief.attention --gpu 0    # the pilot set

EAGLE ranks the tiles of a slide by CHIEF's raw gated-attention score (`attention_raw` of
`models/CHIEF.py` in the EAGLE clone, before the softmax) and takes the top k
(`eagle/eagle_features.py`). It loads `CHIEF_pretraining.pth` without its organ embedding.
A5 does the same on the CTransPath-CHIEF features of the Trident 10× grid (G256l), with
the CHIEF weights of `chief.weight_dir`, whose hash is checked first. EAGLE itself
encodes its tiles with the original CTransPath weights.

Outputs:
- `paths.outputs.chief`/<job>/<slide>.h5: `attention` (one value for each tile, in the order
  of the features file) and `coords`. A slide with this file is not run again.
- `paths.outputs.qc`/chief_check.tsv (the pilot set) or chief_check_<slide table stem>.tsv:
  one row for each slide. A slide passes when it has one finite attention value for
  each tile; the script exits with status 1 if a slide fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from aim1.config import load_config
from aim1.versions import sha256_file
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

PATCH_ENCODER = "ctranspath"
WEIGHTS = "CHIEF_pretraining.pth"


def eagle_chief_class(eagle_repo: str | Path) -> type:
    """The CHIEF class of the EAGLE clone (`models/CHIEF.py`)."""
    path = Path(eagle_repo) / "models" / "CHIEF.py"
    spec = importlib.util.spec_from_file_location("eagle_models_chief", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CHIEF


def load_chief(eagle_repo: str | Path, weights: str | Path, sha256: str, device: str) -> torch.nn.Module:
    """CHIEF as EAGLE loads it: small, gated, without the organ embedding, strict."""
    found = sha256_file(weights)
    if found != sha256:
        raise ValueError(f"{weights} has sha256 {found}, not {sha256} (configs/aim1.yaml, chief)")
    model = eagle_chief_class(eagle_repo)(size_arg="small", dropout=True, n_classes=2)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state.pop("organ_embedding", None)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.no_grad()
def tile_attention(model: torch.nn.Module, features: np.ndarray, device: str) -> np.ndarray:
    """CHIEF's raw attention score of each tile (EAGLE's `attention_raw`)."""
    h = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
    return model(h)["attention_raw"][0].float().cpu().numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--slides", help="slide table with cohort, slide_id, path, mpp_x (default: the pilot set)")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t, ch = cfg["trident"], cfg["chief"]
    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    out_root = cfg.output("chief")
    grid = next(g for g, v in t["grids"].items() if PATCH_ENCODER in v["encoders"])
    g = t["grids"][grid]
    device = f"cuda:{args.gpu}"
    weights = Path(ch["weight_dir"]) / WEIGHTS
    model = load_chief(cfg["eagle"]["repo_dir"], weights, ch["sha256"][WEIGHTS], device)

    rows = []
    for job in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"]):
        grid_dir = job.job_dir / coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
        for stem in job.stems:
            row = {"cohort": job.cohort, "stem": stem}
            features = grid_dir / f"features_{PATCH_ENCODER}" / f"{stem}.h5"
            out = out_root / job.job_dir.relative_to(root) / f"{stem}.h5"
            if not features.is_file():
                rows.append(row | {"status": "no features file"})
                continue
            with h5py.File(features) as f:
                n_tiles = f["features"].shape[0]
                if not out.is_file():
                    coords = f["coords"][:]
                    attention = tile_attention(model, f["features"][:], device)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with h5py.File(out, "w") as o:
                        o.create_dataset("attention", data=attention)
                        o.create_dataset("coords", data=coords)
                cached_coords = f["coords"][:]
            with h5py.File(out) as o:
                attention, coords = o["attention"][:], o["coords"][:]
            rows.append(row | {"n_tiles": n_tiles, "n_attention": len(attention),
                               "all_finite": bool(np.isfinite(attention).all()),
                               "same_coords": bool(np.array_equal(coords, cached_coords)),
                               "min": float(attention.min()), "max": float(attention.max()), "status": "ok"})

    table = pd.DataFrame(rows)
    table["passes"] = (table["status"].eq("ok") & table.get("n_attention").eq(table.get("n_tiles"))
                       & table.get("all_finite").eq(True) & table.get("same_coords").eq(True))
    qc = cfg.output("qc")
    qc.mkdir(parents=True, exist_ok=True)
    check = qc / ("chief_check.tsv" if args.slides is None else f"chief_check_{slides_path.stem}.tsv")
    table.to_csv(check, sep="\t", index=False, float_format="%.6g")
    extra = {"trident_root": str(root), "chief_root": str(out_root), "grid": grid, "weights": str(weights),
             "eagle_commit": cfg["eagle"]["commit"], "device": device}
    write_provenance(check, inputs=[slides_path], config_path=cfg.path, extra=extra)
    write_provenance(out_root, inputs=[slides_path], config_path=cfg.path, append=True, extra=extra)
    print(f"{int(table['passes'].sum())} of {len(table)} slides have one finite CHIEF attention value "
          f"for each tile. Table: {check}")
    return 0 if table["passes"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
