"""The grid maps. For each tile of a grid, the tile of a parent grid that contains its center.

Run from the root of the repository, after `source configs/env.sh`, when Trident has made
all four grids of the slides:

    uv run python -m aim1.tiling.grid_map --slides <table> [<table> ...]
    uv run python -m aim1.tiling.grid_map --slides <table> --annotation-slides <annotation_only.tsv>

`grid_maps.parents` gives the pairs: each tile of G112, G128 and G256h gets its G256l
tile (the detector scores, A4), and each tile of G112, G128 and G256l gets its G256h
tile (the CARE region weights, A7).

The center of a tile is its level-0 corner plus half its side (`patch_size_level0`).
Its parent is the parent tile whose square [x, x + side) × [y, y + side) contains the
center. Trident puts the tiles of a grid on one lattice from the slide origin, with a
step of one tile side, so the parent is found from its lattice cell. A coordinates file
that is not on the lattice stops the map of the slide. A tile with no parent tile (the
parent grid has no tile there) gets -1. The indices are rows of the coordinates files,
in their order.

Output: for each slide, `paths.outputs.gridmaps`/<job directory>/<slide>.h5, with one
int64 dataset `<grid>/<parent grid>` for each pair. A map that exists is kept, and its
counts are read from it. The table `<gridmaps>/<table stem>_grid_maps.tsv` gives, for
each slide and pair, the number of tiles and the number of tiles without a parent tile,
with provenance. The exit status is 1 if a slide has a problem.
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
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output, read_slides
from aim1.tiling.run_trident import coords_dir_name


def parent_index(child_xy, child_side: float, parent_xy, parent_side: float) -> np.ndarray:
    """For each child tile, the row of the parent tile that contains its center, or -1."""
    child_xy = np.asarray(child_xy, dtype=np.int64).reshape(-1, 2)
    parent_xy = np.asarray(parent_xy, dtype=np.int64).reshape(-1, 2)
    if child_side != int(child_side) or parent_side != int(parent_side):
        raise ValueError(f"tile sides {child_side} and {parent_side} are not whole level-0 pixels")
    step = int(parent_side)
    if (parent_xy % step).any():
        raise ValueError(f"the parent tiles are not on the lattice of step {step}")
    result = np.full(len(child_xy), -1, dtype=np.int64)
    if not len(child_xy) or not len(parent_xy):
        return result
    cells = (2 * child_xy + int(child_side)) // (2 * step)   # twice the center, in integers
    parent_cells = parent_xy // step
    width = int(max(cells[:, 0].max(), parent_cells[:, 0].max())) + 1
    keys = cells[:, 1] * width + cells[:, 0]
    parent_keys = parent_cells[:, 1] * width + parent_cells[:, 0]
    order = np.argsort(parent_keys, kind="stable")
    ranked = parent_keys[order]
    if (np.diff(ranked) == 0).any():
        raise ValueError("two parent tiles have the same position")
    at = np.minimum(np.searchsorted(ranked, keys), len(ranked) - 1)
    found = ranked[at] == keys
    result[found] = order[at[found]]
    return result


def read_coords(path: Path) -> tuple[np.ndarray, float]:
    if not path.is_file():
        raise FileNotFoundError(f"no coordinates file {path.name}")
    if path.with_name(path.name + ".lock").exists():
        raise ValueError("Trident still has a lock on the coordinates file")
    with h5py.File(path) as f:
        return f["coords"][:], float(f["coords"].attrs["patch_size_level0"])


def _row(stem: str, child: str, parent: str, index=None, problems: str = "") -> dict:
    return {"slide": stem, "grid": child, "parent_grid": parent,
            "tiles": None if index is None else len(index),
            "no_parent": None if index is None else int((index < 0).sum()), "problems": problems}


def map_slide(job_dir: Path, stem: str, grid_dirs: dict[str, str], parents: dict[str, list[str]],
              out: Path) -> list[dict]:
    """Write the grid maps of one slide (or keep the existing file) and count its tiles."""
    pairs = [(child, parent) for parent, children in parents.items() for child in children]
    if out.is_file():
        with h5py.File(out) as f:
            return [_row(stem, c, p, f[f"{c}/{p}"][:]) for c, p in pairs]
    try:
        grids = {g: read_coords(Path(job_dir) / grid_dirs[g] / "patches" / f"{stem}_patches.h5")
                 for g in dict.fromkeys(g for pair in pairs for g in pair)}
        maps = {(c, p): parent_index(*grids[c], *grids[p]) for c, p in pairs}
    except FileNotFoundError as e:
        return [_row(stem, c, p, problems=f"no_coords: {e}") for c, p in pairs]
    except (OSError, ValueError, KeyError) as e:
        return [_row(stem, c, p, problems=f"map: {e}") for c, p in pairs]
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".tmp")
    with h5py.File(partial, "w") as f:
        for (c, p), index in maps.items():
            d = f.create_dataset(f"{c}/{p}", data=index)
            d.attrs.update({"side_level0": grids[c][1], "parent_side_level0": grids[p][1]})
    os.replace(partial, out)
    return [_row(stem, c, p, maps[(c, p)]) for c, p in pairs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", nargs="+", required=True, help="slide tables, e.g. cohort manifests")
    parser.add_argument("--annotation-slides", help="slide table in the exact annotation_only job directory")
    parser.add_argument("--out", help="summary table (default: <gridmaps>/<first table stem>_grid_maps.tsv)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    slides, tables = read_slides(cfg, args.slides, args.annotation_slides)
    root, maps_root = cfg.output("trident"), cfg.output("gridmaps")
    out = check_output(cfg, args.out or maps_root / f"{Path(args.slides[0]).stem}_grid_maps.tsv")
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    parents = cfg["grid_maps"]["parents"]
    used = dict.fromkeys([*parents, *(c for children in parents.values() for c in children)])

    rows, inputs = [], list(tables)
    for r in slides.itertuples():
        job_dir, stem = Path(r.job_dir), Path(r.path).stem
        rel = job_dir.relative_to(root) if job_dir.is_relative_to(root) else Path(job_dir.name)
        inputs += [p for g in used if (p := job_dir / grid_dirs[g] / "patches" / f"{stem}_patches.h5").is_file()]
        rows += [{"cohort": r.cohort, "job_dir": str(rel), **row}
                 for row in map_slide(job_dir, stem, grid_dirs, parents, maps_root / rel / f"{stem}.h5")]

    table = pd.DataFrame(rows, columns=["cohort", "job_dir", "slide", "grid", "parent_grid",
                                        "tiles", "no_parent", "problems"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=inputs, config_path=cfg.path,
                     extra={"step": "grid_maps", "trident_root": str(root), "parents": parents})
    print(table.groupby(["cohort", "grid", "parent_grid"], sort=False)[["tiles", "no_parent"]].sum().to_string())
    failed = table[table["problems"] != ""]
    for r in failed.itertuples():
        print(f"FAIL {r.job_dir} {r.slide} {r.grid}->{r.parent_grid}: {r.problems}")
    print(f"{table['slide'].nunique()} slides, {len(failed)} pairs with a problem. Table: {out}")
    return 1 if len(failed) else 0


if __name__ == "__main__":
    sys.exit(main())
