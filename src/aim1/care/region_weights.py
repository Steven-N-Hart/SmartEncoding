"""CARE's region weights, for arm A7.

Run from the root of the repository, after `source configs/env.sh`, when Trident's CARE
output exists (`aim1.tiling.run_trident --slide-encoders care`):

    uv run python -m aim1.care.region_weights --gpu 0    # the pilot set

Trident runs CARE as a slide encoder on the CONCH v1.5 features and keeps only the slide
embedding. The weights of A7 are the matrix A of CARE's last pooling step (Supplementary
Methods, "CARE regions (arm A7)"): A = (coverage + attention) / 2 for each region, because
`wsi_rate` is 1. Coverage is the share of the slide's tiles in the region (0 for a region
of 0 or 1 tile), and attention is a softmax over the gated-attention scores of the regions.
`read_regions` does what `CareSSL.get_region_attention` does and also keeps the slide
embedding of the same pass, so that it can be compared with Trident's output. The inputs are
those of Trident's CARE encoder (`care_inputs`), and the model comes from Trident's factory.

Outputs:
- `paths.outputs.care`/<job>/<slide>.h5: `tile_region` (the region of each tile, −1 for a
  tile in no region), `region_weight` (A), `region_tiles` (the tiles of each region, as
  CARE counts them), `embedding` and `coords`. A slide with this file is not run again.
- `paths.outputs.qc`/care_check.tsv (the pilot set) or care_check_<slide table stem>.tsv:
  one row for each slide, with the difference from Trident's embedding. The script
  exits with status 1 if a slide is not equal (`care.embedding_max_abs_diff`) or has no
  Trident output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from aim1.config import load_config
from aim1.features.cache_check import compare
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs, slide_encoder_grid

OUTPUTS = ("tile_region", "region_weight", "region_tiles", "embedding", "coords")


def care_inputs(features: np.ndarray, coords: np.ndarray, patch_size_level0: int, device: str):
    """Trident's CARE encoder inputs: the features, the tile coordinates in tiles (level-0
    pixels // patch_size_level0) and the number of tiles, each with a batch of one."""
    x = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)[None]
    c = torch.from_numpy(np.asarray(coords).astype(np.int64) // int(patch_size_level0)).to(device)[None]
    n = torch.full((1,), x.shape[1], dtype=torch.long, device=device)
    return x, n, c


@torch.no_grad()
def read_regions(care, x, n, c) -> dict[str, np.ndarray]:
    """`CareSSL.get_region_attention`, keeping the slide embedding of the same pass."""
    h = care.patch_dim(x)
    tile_region, _, tokens, n_regions, _, counts = care.adaptive_region_embedder(h, n, c, return_attention=True)
    region_tiles = counts.clone()                   # mil_embedding sets counts of -1 and 1 to 0 in place
    bg_mask = torch.arange(tokens.shape[1], device=n_regions.device)[None] < n_regions[:, None]
    wsi_token, weight = care.mil_embedding(tokens, bg_mask, n_regions, counts, return_weight=True)
    return {"embedding": wsi_token[0, 0].float().cpu().numpy(),
            "tile_region": tile_region[0].cpu().numpy(),
            "region_weight": weight[0, 0].float().cpu().numpy(),
            "region_tiles": region_tiles[0].cpu().numpy()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--slides", help="slide table with cohort, slide_id, path, mpp_x (default: the pilot set)")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t, max_diff = cfg["trident"], cfg["care"]["embedding_max_abs_diff"]
    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    out_root = cfg.output("care")

    from trident.slide_encoder_models.load import encoder_factory, slide_to_patch_encoder_name
    grid = slide_encoder_grid(t, "care", slide_to_patch_encoder_name)
    g = t["grids"][grid]
    patch_encoder = slide_to_patch_encoder_name["care"]
    device = f"cuda:{args.gpu}"
    care = encoder_factory("care").to(device).eval().model.care

    rows = []
    for job in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"]):
        grid_dir = job.job_dir / coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
        for stem in job.stems:
            row = {"cohort": job.cohort, "stem": stem}
            features = grid_dir / f"features_{patch_encoder}" / f"{stem}.h5"
            trident_out = grid_dir / "slide_features_care" / f"{stem}.h5"
            out = out_root / job.job_dir.relative_to(root) / f"{stem}.h5"
            if not features.is_file():
                rows.append(row | {"status": "no features file"})
                continue
            if out.is_file():
                with h5py.File(out) as f:
                    r = {k: f[k][:] for k in OUTPUTS}
            else:
                with h5py.File(features) as f:
                    feats, coords = f["features"][:], f["coords"][:]
                    patch_size_level0 = int(f["coords"].attrs["patch_size_level0"])
                r = read_regions(care, *care_inputs(feats, coords, patch_size_level0, device)) | {"coords": coords}
                out.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(out, "w") as f:
                    for k in OUTPUTS:
                        f.create_dataset(k, data=r[k])
            row |= {"n_tiles": len(r["tile_region"]), "n_regions": len(r["region_weight"]),
                    "tiles_without_region": int((r["tile_region"] == -1).sum()),
                    "weight_sum": float(r["region_weight"].sum()), "max_weight": float(r["region_weight"].max())}
            if not trident_out.is_file():
                rows.append(row | {"status": "no Trident CARE output"})
                continue
            with h5py.File(trident_out) as f:
                trident_emb = f["features"][:]
            c = compare(r["embedding"][None], trident_emb[None])
            rows.append(row | {"max_abs_diff": c["max_abs_diff"], "max_abs_trident": c["max_abs_cache"],
                               "cosine": c["min_cosine"], "status": "ok"})

    table = pd.DataFrame(rows)
    ok = table["status"].eq("ok")
    table["equal"] = ok & table.get("max_abs_diff", pd.Series(np.nan, index=table.index)).le(max_diff)
    qc = cfg.output("qc")
    qc.mkdir(parents=True, exist_ok=True)
    check = qc / ("care_check.tsv" if args.slides is None else f"care_check_{slides_path.stem}.tsv")
    table.to_csv(check, sep="\t", index=False, float_format="%.6g")
    write_provenance(check, inputs=[slides_path], config_path=cfg.path,
                     extra={"trident_root": str(root), "care_root": str(out_root), "grid": grid, "device": device})
    write_provenance(out_root, inputs=[slides_path], config_path=cfg.path, append=True,
                     extra={"trident_root": str(root), "grid": grid, "device": device})
    if ok.any():
        d = table[ok]
        print(f"{len(d)} slides: regions {d['n_regions'].min()} to {d['n_regions'].max()}; "
              f"largest difference from Trident {d['max_abs_diff'].max():.3g}; smallest cosine {d['cosine'].min():.7f}")
    print(f"{int(table['equal'].sum())} of {len(table)} slides have the embedding of Trident's CARE "
          f"(largest absolute difference {max_diff} or less). Table: {check}")
    return 0 if table["equal"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
