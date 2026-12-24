"""The test bags of arms A1, A2, A3, A4, A5 and A7 (the bag index store).

Run from the root of the repository, after `source configs/env.sh`, when the packed caches,
the grid maps, the detector scores, the CHIEF attention and the CARE region weights of a
cohort exist:

    OMP_NUM_THREADS=1 uv run python -m aim1.select.make_bags --cohorts tcga_brca camelyon16 camelyon17 --workers 32

For each cohort, bag, grid, arm, budget (`aim1.select.budgets`) and draw, the arm
(`aim1.select.arms`) selects tiles of the bag. A random arm has `seeds.test_draws` draws, and
A5 and A7 have one. The seed of a draw has the key
test_bag|cohort|bag|grid|arm|budget|draw. The arms use no task labels. Excluded slides
are in no bag.

The side data of the arms on each grid:

- A2: the tile centers, in tile sides of the grid.
- A3: the k-means clusters of the G256l CTransPath-CHIEF embeddings of the bag (packed
  cache), for k = min(b, k_max) (`aim1.select.clusters`; seed key a3_kmeans|cohort|bag|G256l|A3).
  A tile of another grid takes the cluster of its G256l parent tile, or of the nearest
  G256l tile of its slide when it has no parent tile.
- A4: the tiles that the detector fit of the bag's split flags. A TCGA-BRCA bag of
  outer fold k uses fit tcga_k, and a CAMELYON bag of group j fit camelyon_j.
  A G256l tile is flagged when its score is at least the fit's threshold (fits.tsv).
  A tile of another grid takes the flag of its G256l parent tile; without one, it is not flagged.
- A5: the CHIEF attention of the G256l parent tile (`paths.outputs.chief`).
- A7: the CARE weight of the region of the G256h parent tile (`paths.outputs.care`).
  For A5 and A7, a tile without a parent tile has the score -inf.

The tiles of a bag are those of its slides, in sorted order, and of each slide in the order
of its coordinates file. The `row` of a tile is its row in the coordinates file and in the
features file of its slide. Its row in a packed cache is `start + row` (`<encoder>_index.tsv`).

Outputs, in `paths.outputs.bags`/<cohort>/ (one provenance file for the directory and one
for each table):

- bags.tsv: one row for each slide of a bag: the bag, the slide, the outer fold, the A4 fit
  and the number of tiles on each grid.
- <grid>/<arm>/<budget>.parquet: one row for each selected tile: bag, draw, slide and row,
  in the order of the bags and draws. Read `bag` and `slide` with
  `pd.read_parquet(path, filters=[("bag", "in", bags)])`.
- <grid>/A2/cells.tsv: for each bag and budget, the cell side (in tile sides) and the cells
  that hold a tile.
- <grid>/A4/flagged.tsv: for each bag and budget, the flagged tiles, b, and whether fewer
  than b tiles are flagged (a short bag).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.select.arms import SELECT, Bag, cell_count, cell_side, draws
from aim1.select.budgets import bag_budgets, bag_slides
from aim1.select.clusters import clusters_for_budget, kmeans, parent_or_nearest
from aim1.tiling.grid_map import read_coords
from aim1.tiling.run_trident import coords_dir_name

LOW, HIGH = "G256l", "G256h"   # the grids of the detector and CHIEF scores, and of the CARE regions
LOW_ENCODER = "ctranspath"
ARMS = ("A1", "A2", "A3", "A4", "A5", "A7")
FOLD_TABLES = {"tcga_brca": "tcga_folds.tsv", "camelyon16": "camelyon_folds.tsv", "camelyon17": "camelyon_folds.tsv"}
FIT_PREFIX = {"tcga_brca": "tcga", "camelyon16": "camelyon", "camelyon17": "camelyon"}
FLUSH_ROWS = 4_000_000   # rows of one parquet file kept in memory before they are written
SCHEMA = pa.schema([("bag", pa.string()), ("draw", pa.int8()), ("slide", pa.string()), ("row", pa.int32())])

_STATE: dict = {}


def inherit(values: np.ndarray, parent: np.ndarray, missing) -> np.ndarray:
    """The value of the parent tile of each tile, and `missing` for a tile without one (-1)."""
    parent = np.asarray(parent, dtype=np.int64)
    out = np.asarray(values)[np.maximum(parent, 0)]
    return np.where(parent >= 0, out, missing)


@dataclass
class GridSides:
    """The side data of the arms for one bag on one grid. `clusters(k)` gives the cluster of each tile."""
    centers: np.ndarray
    clusters: Callable[[int], np.ndarray]
    flagged: np.ndarray
    chief: np.ndarray
    care: np.ndarray


def arm_side_data(bag: Bag, b: int, sides: GridSides, k_max: int, allocation_seed: int) -> dict[str, dict]:
    """The side data of each arm for a budget of b tiles."""
    return {"A1": {},
            "A2": {"centers": sides.centers, "cell_side": cell_side(bag, sides.centers, b)},
            "A3": {"clusters": sides.clusters(clusters_for_budget(b, k_max)), "allocation_seed": allocation_seed},
            "A4": {"flagged": sides.flagged},
            "A5": {"score": sides.chief},
            "A7": {"score": sides.care}}


def bag_draws(cohort: str, bag: Bag, grid: str, sides: GridSides, budgets: dict, arms, test_draws: int,
              k_max: int) -> Iterator[tuple[str, str, int, int, np.ndarray, dict]]:
    """(arm, budget, b, draw, tile indices, side data) for every arm, budget and draw of a bag on a grid."""
    for name, b in bag_budgets(bag.n, budgets):
        alloc_seed = seeds.seed("a3_allocation", cohort=cohort, bag=bag.name, grid=grid, arm="A3", budget=name)
        side = arm_side_data(bag, b, sides, k_max, alloc_seed)
        for arm in arms:
            for d in range(draws(arm, test_draws)):
                seed = seeds.seed("test_bag", cohort=cohort, bag=bag.name, grid=grid, arm=arm, budget=name, draw=d)
                yield arm, name, b, d, SELECT[arm](bag, b, seed, side[arm]), side[arm]


def _init(state: dict) -> None:
    _STATE.update(state)
    _STATE["embeddings"] = np.load(state["embedding_path"], mmap_mode="r")
    _STATE["scores"] = {fit: np.load(p, mmap_mode="r") for fit, p in state["score_paths"].items()}


def _coords(job: str, slide: str, grid: str) -> tuple[np.ndarray, float]:
    s = _STATE
    return read_coords(s["trident"] / job / s["grid_dirs"][grid] / "patches" / f"{slide}_patches.h5")


def _read(path: Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    with h5py.File(path) as f:
        return {n: f[n][:] for n in names}


def bag_rows(item: tuple[str, list[tuple[str, str]], str]) -> dict:
    """The selections of one bag on every grid, and its A2 cells and A4 flags."""
    bag, slides, fit = item
    s = _STATE
    grids, names = list(s["grids"]), tuple(sl for _, sl in slides)
    coords = {g: [_coords(job, sl, g) for job, sl in slides] for g in grids}
    sizes = {g: tuple(len(xy) for xy, _ in coords[g]) for g in grids}
    for g in grids:
        for sl, n in zip(names, sizes[g]):
            if s["expected"][g][sl] != n:
                raise ValueError(f"{bag}: {sl} has {n} {g} tiles, the packed cache {s['expected'][g][sl]}")
    centers_px = {g: [xy.astype(np.float64) + side / 2.0 for xy, side in coords[g]] for g in grids}

    # The scores of the G256l and G256h tiles, in bag order.
    rows = [s["low_rows"][sl] for sl in names]
    x_low = np.concatenate([s["embeddings"][a:b] for a, b in rows]).astype(np.float64)
    flagged_low = np.concatenate([s["scores"][fit][a:b] for a, b in rows]) >= s["thresholds"][fit]
    chief, care = [], []
    for (job, sl), (xy, _), (xy_high, _) in zip(slides, coords[LOW], coords[HIGH]):
        a = _read(s["chief"] / job / f"{sl}.h5", ("attention", "coords"))
        c = _read(s["care"] / job / f"{sl}.h5", ("tile_region", "region_weight", "coords"))
        if not np.array_equal(a["coords"], xy) or not np.array_equal(c["coords"], xy_high):
            raise ValueError(f"{bag}: the CHIEF or CARE coordinates of {sl} differ from its tiles")
        chief.append(a["attention"].astype(np.float64))
        care.append(inherit(c["region_weight"].astype(np.float64), c["tile_region"], -np.inf))
    chief_low, care_high = np.concatenate(chief), np.concatenate(care)

    labels_low: dict[int, np.ndarray] = {}

    def low_labels(k: int) -> np.ndarray:
        if k not in labels_low:
            seed = seeds.seed("a3_kmeans", cohort=s["cohort"], bag=bag, grid=LOW, arm="A3")
            labels_low[k] = kmeans(x_low, k, seed, **s["kmeans"])
        return labels_low[k]

    def parents(g: str, parent: str, nearest: bool = False) -> np.ndarray:
        if g == parent:
            return np.arange(sum(sizes[g]))
        offsets, out = np.cumsum([0, *sizes[parent]]), []
        for i, (job, sl) in enumerate(slides):
            with h5py.File(s["gridmaps"] / job / f"{sl}.h5") as f:
                p = f[f"{g}/{parent}"][:]
            if nearest and (p < 0).any():
                p = parent_or_nearest(p, centers_px[g][i], centers_px[parent][i])
            out.append(np.where(p >= 0, p + offsets[i], -1))
        return np.concatenate(out)

    out = {"bag": bag, "slides": names, "sizes": sizes, "selections": {}, "cells": [], "flagged": []}
    for g in grids:
        b_ = Bag(bag, names, sizes[g])
        p_low, p_near, p_high = parents(g, LOW), parents(g, LOW, nearest=True), parents(g, HIGH)
        sides = GridSides(
            centers=np.concatenate([c / side for c, (_, side) in zip(centers_px[g], coords[g])]),
            clusters=lambda k, p=p_near: low_labels(k)[p],
            flagged=inherit(flagged_low, p_low, False).astype(bool),
            chief=inherit(chief_low, p_low, -np.inf), care=inherit(care_high, p_high, -np.inf))
        n_flagged = int(sides.flagged.sum())
        for arm, name, b, d, idx, side in bag_draws(s["cohort"], b_, g, sides, s["budgets"], s["arms"],
                                                    s["test_draws"], s["k_max"]):
            slide_pos, row = b_.locate(idx)
            out["selections"].setdefault((g, arm, name), []).append(
                (np.full(len(idx), d, dtype=np.int8), slide_pos.astype(np.int16), row.astype(np.int32)))
            if d == 0 and arm == "A2":
                out["cells"].append({"grid": g, "bag": bag, "budget": name, "N": b_.n, "b": b,
                                     "cell_side": side["cell_side"],
                                     "cells": cell_count(b_, side["centers"], side["cell_side"])})
            if d == 0 and arm == "A4":
                out["flagged"].append({"grid": g, "bag": bag, "fit": fit, "budget": name, "N": b_.n, "b": b,
                                       "flagged": n_flagged, "short": n_flagged < b})
    out["selections"] = {k: tuple(np.concatenate(c) for c in zip(*parts)) for k, parts in out["selections"].items()}
    return out


class BagStore:
    """The parquet files of one cohort, one for each grid, arm and budget, written in bag order."""

    def __init__(self, root: Path):
        self.root, self.writers, self.parts, self.rows = root, {}, defaultdict(list), defaultdict(int)

    def path(self, key: tuple[str, str, str]) -> Path:
        grid, arm, budget = key
        return self.root / grid / arm / f"{budget}.parquet"

    def add(self, key, bag: str, slides: tuple[str, ...], draw, slide_pos, row) -> None:
        self.parts[key].append((bag, slides, draw, slide_pos, row))
        self.rows[key] += len(row)
        if self.rows[key] >= FLUSH_ROWS:
            self._flush(key)

    def _flush(self, key) -> None:
        parts, self.rows[key] = self.parts.pop(key, []), 0
        if not parts:
            return
        lengths = [len(p[4]) for p in parts]
        bag_codes = np.repeat(np.arange(len(parts), dtype=np.int32), lengths)
        bases = np.cumsum([0, *(len(p[1]) for p in parts)])[:-1]
        slide_codes = np.concatenate([p[3].astype(np.int32) + base for p, base in zip(parts, bases)])
        table = pa.table({
            "bag": pa.DictionaryArray.from_arrays(bag_codes, pa.array([p[0] for p in parts])).cast(pa.string()),
            "draw": np.concatenate([p[2] for p in parts]),
            "slide": pa.DictionaryArray.from_arrays(slide_codes, pa.array([s for p in parts for s in p[1]])).cast(pa.string()),
            "row": np.concatenate([p[4] for p in parts])}, schema=SCHEMA)
        if key not in self.writers:
            self.path(key).parent.mkdir(parents=True, exist_ok=True)
            self.writers[key] = pq.ParquetWriter(self.path(key), SCHEMA, compression="zstd")
        self.writers[key].write_table(table)

    def close(self) -> list[Path]:
        for key in list(self.parts):
            self._flush(key)
        for w in self.writers.values():
            w.close()
        return sorted(self.path(k) for k in self.writers)


def split_fits(cohort: str, bags: dict[str, list[str]], folds: pd.DataFrame) -> dict[str, tuple[int, str]]:
    """The outer fold of each bag and the detector fit that A4 uses for it."""
    if cohort not in FIT_PREFIX:
        raise ValueError(f"{cohort}: no detector fit rule for the A4 test bags")
    if cohort == "tcga_brca":
        fold = dict(zip(folds["patient_id"].astype(str), folds["outer_fold"]))
        of = {bag: fold.get(bag) for bag in bags}
    else:
        f = folds[folds["cohort"] == cohort]
        fold = dict(zip(f["slide_id"].astype(str), f["outer_fold"]))
        of = {bag: fold.get(slides[0]) for bag, slides in bags.items()}
    missing = sorted(b for b, k in of.items() if k is None)
    if missing:
        raise ValueError(f"{cohort}: {len(missing)} bags have no outer fold, for example {missing[0]}")
    return {bag: (int(k), f"{FIT_PREFIX[cohort]}_{int(k)}") for bag, k in of.items()}


def make_cohort(cfg, cohort: str, out_dir: Path, workers: int, max_bags: int | None, arms) -> None:
    t, sel = cfg["trident"], cfg["selection"]
    grids = {g: v["encoders"] for g, v in t["grids"].items()}
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    packed = cfg.output("packed") / cohort
    index_paths = {g: packed / f"{es[0]}_index.tsv" for g, es in grids.items()}
    index_paths[LOW] = packed / f"{LOW_ENCODER}_index.tsv"
    indexes = {g: pd.read_csv(p, sep="\t") for g, p in index_paths.items()}
    expected = {g: {r.slide: int(r.stop - r.start) for r in ix.itertuples()} for g, ix in indexes.items()}
    low = indexes[LOW]

    manifest_path = cfg.output("manifests") / f"{cohort}.tsv"
    excluded_path = cfg.output("qc") / "excluded_slides_v2.csv"
    folds_path = cfg.output("splits") / FOLD_TABLES[cohort]
    fits_path = cfg.output("detector") / "fits.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t", dtype={"slide_id": str, "patient_id": str})
    excluded = pd.read_csv(excluded_path)
    excluded = set(excluded.loc[excluded["status"] == "excluded", "slide_id"].astype(str))
    manifest = manifest[~manifest["slide_id"].isin(excluded)]
    for g, e in expected.items():
        missing = set(manifest["slide_id"]) - set(e)
        if missing:
            raise ValueError(f"{cohort} {g}: {len(missing)} slides are not in the packed cache, for example {sorted(missing)[0]}")
    bags = bag_slides(manifest, cfg["design_choices"]["bag_unit"][cohort])
    fits = split_fits(cohort, bags, pd.read_csv(folds_path, sep="\t", dtype={"patient_id": str, "slide_id": str}))
    thresholds = dict(pd.read_csv(fits_path, sep="\t")[["fit", "threshold"]].itertuples(index=False))
    job = dict(zip(low["slide"], low["job_dir"]))
    items = [(bag, [(job[sl], sl) for sl in slides], fits[bag][1]) for bag, slides in bags.items()]
    if max_bags:
        items = items[:max_bags]
    score_dir = cfg.output("detector") / "scores" / cohort
    state = {
        "cohort": cohort, "grids": grids, "grid_dirs": grid_dirs, "trident": cfg.output("trident"),
        "gridmaps": cfg.output("gridmaps"), "chief": cfg.output("chief"), "care": cfg.output("care"),
        "expected": expected, "low_rows": {r.slide: (int(r.start), int(r.stop)) for r in low.itertuples()},
        "embedding_path": packed / f"{LOW_ENCODER}.npy",
        "score_paths": {f: score_dir / f"{f}.npy" for f in sorted({it[2] for it in items})},
        "thresholds": thresholds, "budgets": dict(cfg["budgets"]), "arms": list(arms),
        "test_draws": int(cfg["seeds"]["test_draws"]), "k_max": int(sel["a3"]["k_max"]), "kmeans": dict(sel["a3"]["kmeans"]),
    }
    print(f"{cohort}: {len(items)} bags, {sum(len(it[1]) for it in items)} slides, arms {', '.join(arms)}, "
          f"{workers} workers", flush=True)

    out_dir.mkdir(parents=True)
    store, slide_rows, cells, flagged = BagStore(out_dir), [], [], []
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap(bag_rows, items, chunksize=1), 1):
            for key, (d, sp, row) in sorted(r["selections"].items()):
                store.add(key, r["bag"], r["slides"], d, sp, row)
            fold, fit = fits[r["bag"]]
            for j, sl in enumerate(r["slides"]):
                slide_rows.append({"bag": r["bag"], "slide": sl, "outer_fold": fold, "a4_fit": fit,
                                   **{f"N_{g}": r["sizes"][g][j] for g in grids}})
            cells += r["cells"]
            flagged += r["flagged"]
            if i % 100 == 0 or i == len(items):
                print(f"{cohort}: {i} of {len(items)} bags", flush=True)
    parquets = store.close()

    inputs = [manifest_path, excluded_path, folds_path, fits_path, *index_paths.values(),
              provenance_path(packed / f"{LOW_ENCODER}.npy"), *state["score_paths"].values(),
              provenance_path(cfg.output("chief")), provenance_path(cfg.output("care")),
              cfg.output("gridmaps") / f"{cohort}_grid_maps.tsv"]
    extra = {"step": "make_bags", "cohort": cohort, "bags": len(items), "arms": list(arms),
             "budgets": state["budgets"], "test_draws": state["test_draws"], "selection": dict(sel),
             "parquet_files": len(parquets)}
    tables = [(out_dir / "bags.tsv", pd.DataFrame(slide_rows))]
    if "A2" in arms:
        c = pd.DataFrame(cells)
        tables += [(out_dir / g / "A2" / "cells.tsv", c[c["grid"] == g].drop(columns="grid")) for g in grids]
    if "A4" in arms:
        f = pd.DataFrame(flagged)
        tables += [(out_dir / g / "A4" / "flagged.tsv", f[f["grid"] == g].drop(columns="grid")) for g in grids]
    for path, table in tables:
        table.to_csv(path, sep="\t", index=False, float_format="%.6g")
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
    write_provenance(out_dir, inputs=inputs, config_path=cfg.path, extra=extra)
    if "A4" in arms:
        f = pd.DataFrame(flagged)
        print(f"{cohort}: share of short A4 bags (fewer flagged tiles than b), by budget:")
        order = [name for name, _ in bag_budgets(10**6, state["budgets"])]
        print(f.groupby(["budget", "grid"])["short"].mean().unstack().reindex(order).round(3).to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohorts", nargs="+", default=["tcga_brca", "camelyon16", "camelyon17"])
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--bags", type=int, help="only the first n bags of each cohort (a test run; give --out)")
    parser.add_argument("--out", help="output directory (default: paths.outputs.bags)")
    args = parser.parse_args(argv)
    if args.bags and not args.out:
        parser.error("a test run with --bags needs --out, so that the store keeps its version directory")
    cfg = load_config()
    root = Path(args.out) if args.out else cfg.output("bags")
    outs = {c: check_output(cfg, root / c) for c in args.cohorts}
    for cohort, out in outs.items():
        make_cohort(cfg, cohort, out, args.workers, args.bags, args.arms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
