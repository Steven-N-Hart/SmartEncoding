"""The cache check: are the sparse embeddings of a tile equal to its cached embedding?

Run from the root of the repository, after `source configs/env.sh`, when the pilot features are extracted,
the cache audit passes on them and the GPU has no other work:

    uv run python -m aim1.features.cache_check --gpu 0                    # every pilot slide and encoder
    uv run python -m aim1.features.cache_check --gpu 0 --encoders uni_v2  # only these encoders

For each slide and encoder, it draws `cache_check.tiles` rows of the coordinates file with
the seed rule (every row if the slide has fewer tiles). The key has the grid but not
the encoder, so the encoders of one grid encode the same tiles. It encodes them alone with
the sparse pipeline (src/aim1/sparse/pipeline.py), at batch size 1 and at the batch size of
the cache, and compares them with the cached rows: the largest absolute
difference, the largest absolute cached value for scale, and the smallest cosine similarity.

The cache encoded each slide in batches of the production size, and the last batch of a
slide is shorter. `n_short_batch` counts the drawn tiles of that batch. The result of a
float16 encoder depends on the size of its batch, so tiles of the last batch can differ from
the cache at the production batch size.

The tolerance is `cache_check.min_cosine`: every drawn tile needs at least this
cosine similarity with its cached embedding, for every encoder and batch size. The column
`within_tolerance` gives the result for each row, and the script exits with status 1 when a
row is below it.

Output: `paths.outputs.qc`/cache_check.tsv, one row for each slide, encoder and batch size,
with provenance. A slide with no features file is listed and not encoded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs


def pick_tiles(n: int, k: int, cohort: str, slide_id: str, grid: str) -> np.ndarray:
    """k distinct rows of n, sorted, drawn with the seed rule."""
    rng = seeds.rng("cache_check", cohort=cohort, bag=slide_id, grid=grid, budget=seeds.budget(count=k))
    return np.sort(rng.choice(n, size=min(k, n), replace=False))


def compare(sparse: np.ndarray, cache: np.ndarray) -> dict:
    """The largest absolute difference and the smallest cosine similarity of matching rows."""
    cos = (sparse * cache).sum(axis=1) / (np.linalg.norm(sparse, axis=1) * np.linalg.norm(cache, axis=1))
    return {"max_abs_diff": float(np.abs(sparse - cache).max()),
            "max_abs_cache": float(np.abs(cache).max()),
            "min_cosine": float(cos.min())}


def within_tolerance(min_cos: pd.Series, tolerance: float) -> pd.Series:
    """A row passes when its smallest cosine similarity is at least the tolerance.
    A row with no comparison (no features file) does not pass."""
    return min_cos.ge(tolerance) & min_cos.notna()


def in_short_batch(picked: np.ndarray, n: int, batch_size: int) -> int:
    """Picked rows that the cache encoded in the last batch of the slide, when it is shorter than the others."""
    return int((picked >= (n // batch_size) * batch_size).sum())


def production_batch_size(cli: dict) -> int:
    """The batch size of the cache: run_batch_of_slides.py uses feat_batch_size, or else batch_size."""
    return cli["feat_batch_size"] if cli["feat_batch_size"] is not None else cli["batch_size"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--slides", help="slide table with cohort, slide_id, path, mpp_x (default: the pilot set)")
    parser.add_argument("--encoders", nargs="*", help="only these encoders (default: every encoder of every grid)")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    parser.add_argument("--out", help="output table (default: <qc>/cache_check.tsv)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t, k = cfg["trident"], cfg["cache_check"]["tiles"]
    min_cosine = cfg["cache_check"]["min_cosine"]
    batch_sizes = [1, production_batch_size(t["cli_defaults"])]
    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    pairs = [(g, e) for g, v in t["grids"].items() for e in v["encoders"]
             if not args.encoders or e in args.encoders]
    unknown = set(args.encoders or ()) - {e for _, e in pairs}
    if unknown:
        parser.error(f"no grid has the encoder(s) {', '.join(sorted(unknown))}")
    # HEROHE folders reuse slide numbers, so a slide is found by its folder and its stem.
    planned = {(job.wsi_dir, stem): (job, mpp)
               for job in plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])
               for stem, mpp in zip(job.stems, job.mpps)}

    from aim1.sparse.pipeline import encode_tiles, load_encoder, open_slide   # imports torch and Trident
    device = f"cuda:{args.gpu}"
    rows = []
    for grid, encoder in pairs:
        g = t["grids"][grid]
        enc = load_encoder(encoder, device)
        for r in slides.itertuples():
            path = Path(r.path)
            if (path.parent, path.stem) not in planned:
                continue                                    # no pixel size: run_trident.py skips it
            job, mpp = planned[(path.parent, path.stem)]
            grid_dir = job.job_dir / coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
            features = grid_dir / f"features_{encoder}" / f"{path.stem}.h5"
            row = {"cohort": r.cohort, "slide_id": r.slide_id, "grid": grid, "encoder": encoder}
            if not features.is_file():
                rows.append(row | {"status": "no features file"})
                continue
            with h5py.File(features) as f:
                n = f["features"].shape[0]
                picked = pick_tiles(n, k, r.cohort, r.slide_id, grid)
                cache = f["features"][picked]
            wsi = open_slide(path, mpp)
            for bs in batch_sizes:
                s = encode_tiles(wsi, grid_dir / "patches" / f"{path.stem}_patches.h5", picked, enc,
                                 batch_size=bs, device=device)
                rows.append(row | {"batch_size": bs, "n_tiles": n, "n_picked": len(picked),
                                   "n_short_batch": in_short_batch(picked, n, batch_sizes[-1]),
                                   **compare(s.features, cache), "read_s": s.read_s, "encode_s": s.encode_s,
                                   "status": "ok"})
            wsi.release()
            print(f"{encoder} {r.cohort} {r.slide_id}: " + ", ".join(
                f"batch {x['batch_size']} max diff {x['max_abs_diff']:.3g}" for x in rows[-len(batch_sizes):]),
                flush=True)
        del enc

    table = pd.DataFrame(rows)
    if "min_cosine" in table:
        table["within_tolerance"] = within_tolerance(table["min_cosine"], min_cosine)
    out = Path(args.out) if args.out else cfg.output("qc") / "cache_check.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    write_provenance(out, inputs=[slides_path], config_path=cfg.path,
                     extra={"trident_root": str(root), "encoders": [e for _, e in pairs],
                            "batch_sizes": batch_sizes, "device": device})
    done = table[table["status"] == "ok"]
    if len(done):
        print(done.groupby(["encoder", "batch_size"], sort=False).agg(
            slides=("slide_id", "count"), max_abs_diff=("max_abs_diff", "max"),
            max_abs_cache=("max_abs_cache", "max"), min_cosine=("min_cosine", "min")).to_string())
    missing = table[table["status"] != "ok"]
    if len(missing):
        print(f"{len(missing)} slide-encoder pairs have no features file and were not checked")
    print(f"Table: {out}")
    below = done[~done["within_tolerance"]] if len(done) else done
    print(f"{len(done) - len(below)} of {len(done)} rows have every tile at cosine similarity {min_cosine} or more.")
    return 1 if len(below) else 0


if __name__ == "__main__":
    sys.exit(main())
