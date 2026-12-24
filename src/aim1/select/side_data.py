"""The side data of the arms for every bag, so that the trainer can draw a new training bag
in each epoch of the primary regime with `aim1.select.arms`.

Run from the root of the repository, after `source configs/env.sh`, when the bag index
store of a cohort exists:

    OMP_NUM_THREADS=1 uv run python -m aim1.select.side_data --cohorts tcga_brca camelyon16 camelyon17 --workers 32
    uv run python -m aim1.select.side_data --cohorts tcga_brca --check 50   # compare with the bag store

A pilot: `--bags 20 --out <new directory below $D>`, then `--check 20 --out <the same directory>`.

The side data is the data that `aim1.select.make_bags` makes for each bag and grid before
it selects tiles; this module uses the functions of `make_bags` and does not change them.
The bags are those of the store's bags.tsv. For each bag, one file
`paths.outputs.bag_sides`/<cohort>/<bag>.npz holds:

- `<grid>.centers`: the tile centers, in tile sides of the grid (A2), and
  `<grid>.cell_side`: the A2 cell side of each budget in `<grid>.budgets`.
- `low.k<k>`: the A3 clusters of the G256l tiles for each k = min(b, k_max) of the bag,
  and `<grid>.p_near`: the G256l tile whose cluster each tile takes.
- `low.flag.<fit>`: the G256l tiles that each detector fit of the cohort flags (A4), and
  `<grid>.p_low`: the G256l parent tile of each tile (-1: none).
- `low.chief`: the CHIEF attention of the G256l tiles (A5).
- `high.care`: the CARE weight of the region of each G256h tile (A7), and `<grid>.p_high`:
  the G256h parent tile of each tile (-1: none).

`arm_side()` makes the side data of an arm for one bag, grid and budget from the file.
A4 takes the flags of the fit that the caller names: a test bag uses the fit of its own
fold (as in the store), and a training bag the fit of the run's outer fold.

`--check n` rebuilds, for the first n bags, every stored draw of every arm, budget and
grid with `arm_side()` and the seed of the store, and stops if one differs.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import aim1.select.make_bags as mb
from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.select.arms import SELECT, Bag, cell_side, draws
from aim1.select.budgets import bag_budgets
from aim1.select.clusters import clusters_for_budget, kmeans, parent_or_nearest
from aim1.tiling.run_trident import coords_dir_name

LOW, HIGH = mb.LOW, mb.HIGH


def cohort_fits(cfg, cohort: str) -> list[str]:
    """Every detector fit of a cohort's splits."""
    n = cfg["splits"]["tcga_folds"] if cohort == "tcga_brca" else len(cfg["splits"]["camelyon_groups"])
    return [f"{mb.FIT_PREFIX[cohort]}_{k}" for k in range(int(n))]


def bag_side(item: tuple[str, list[tuple[str, str]]]) -> dict[str, np.ndarray]:
    """The side data of one bag on every grid (as `make_bags.bag_rows` makes it)."""
    bag, slides = item
    s = mb._STATE
    grids, names = list(s["grids"]), tuple(sl for _, sl in slides)
    coords = {g: [mb._coords(job, sl, g) for job, sl in slides] for g in grids}
    sizes = {g: tuple(len(xy) for xy, _ in coords[g]) for g in grids}
    for g in grids:
        for sl, n in zip(names, sizes[g]):
            if s["expected"][g][sl] != n:
                raise ValueError(f"{bag}: {sl} has {n} {g} tiles, the packed cache {s['expected'][g][sl]}")
    centers_px = {g: [xy.astype(np.float64) + side / 2.0 for xy, side in coords[g]] for g in grids}

    rows = [s["low_rows"][sl] for sl in names]
    x_low = np.concatenate([s["embeddings"][a:b] for a, b in rows]).astype(np.float64)
    out: dict[str, np.ndarray] = {"slides": np.array(names)}
    for fit in s["fits"]:
        out[f"low.flag.{fit}"] = np.concatenate([s["scores"][fit][a:b] for a, b in rows]) >= s["thresholds"][fit]
    chief, care = [], []
    for (job, sl), (xy, _), (xy_high, _) in zip(slides, coords[LOW], coords[HIGH]):
        a = mb._read(s["chief"] / job / f"{sl}.h5", ("attention", "coords"))
        c = mb._read(s["care"] / job / f"{sl}.h5", ("tile_region", "region_weight", "coords"))
        if not np.array_equal(a["coords"], xy) or not np.array_equal(c["coords"], xy_high):
            raise ValueError(f"{bag}: the CHIEF or CARE coordinates of {sl} differ from its tiles")
        chief.append(a["attention"].astype(np.float64))
        care.append(mb.inherit(c["region_weight"].astype(np.float64), c["tile_region"], -np.inf))
    out["low.chief"], out["high.care"] = np.concatenate(chief), np.concatenate(care)

    def parents(g: str, parent: str, nearest: bool = False) -> np.ndarray:
        if g == parent:
            return np.arange(sum(sizes[g]))
        offsets, parts = np.cumsum([0, *sizes[parent]]), []
        for i, (job, sl) in enumerate(slides):
            with h5py.File(s["gridmaps"] / job / f"{sl}.h5") as f:
                p = f[f"{g}/{parent}"][:]
            if nearest and (p < 0).any():
                p = parent_or_nearest(p, centers_px[g][i], centers_px[parent][i])
            parts.append(np.where(p >= 0, p + offsets[i], -1))
        return np.concatenate(parts)

    ks = set()
    for g in grids:
        b_ = Bag(bag, names, sizes[g])
        centers = np.concatenate([c / side for c, (_, side) in zip(centers_px[g], coords[g])])
        budgets = bag_budgets(b_.n, s["budgets"])
        out[f"{g}.sizes"] = np.array(sizes[g], dtype=np.int64)
        out[f"{g}.centers"] = centers
        out[f"{g}.budgets"] = np.array([name for name, _ in budgets])
        out[f"{g}.cell_side"] = np.array([cell_side(b_, centers, b) for _, b in budgets], dtype=np.float64)
        out[f"{g}.p_low"] = parents(g, LOW)
        out[f"{g}.p_near"] = parents(g, LOW, nearest=True)
        out[f"{g}.p_high"] = parents(g, HIGH)
        ks |= {clusters_for_budget(b, s["k_max"]) for _, b in budgets}
    seed = seeds.seed("a3_kmeans", cohort=s["cohort"], bag=bag, grid=LOW, arm="A3")
    for k in sorted(ks):
        out[f"low.k{k}"] = kmeans(x_low, k, seed, **s["kmeans"]).astype(np.int16)
    return out


def arm_side(side: dict, cohort: str, bag: str, grid: str, arm: str, budget: str, b: int, fit: str | None,
             k_max: int) -> dict:
    """The side data of an arm for one bag, grid and budget (b tiles), as `make_bags.arm_side_data`."""
    if arm == "A1":
        return {}
    if arm == "A2":
        names = list(side[f"{grid}.budgets"])
        return {"centers": side[f"{grid}.centers"], "cell_side": float(side[f"{grid}.cell_side"][names.index(budget)])}
    if arm == "A3":
        k = clusters_for_budget(b, k_max)
        return {"clusters": side[f"low.k{k}"].astype(np.int64)[side[f"{grid}.p_near"]],
                "allocation_seed": seeds.seed("a3_allocation", cohort=cohort, bag=bag, grid=grid, arm="A3",
                                              budget=budget)}
    if arm == "A4":
        return {"flagged": mb.inherit(side[f"low.flag.{fit}"], side[f"{grid}.p_low"], False).astype(bool)}
    if arm == "A5":
        return {"score": mb.inherit(side["low.chief"], side[f"{grid}.p_low"], -np.inf)}
    if arm == "A7":
        return {"score": mb.inherit(side["high.care"], side[f"{grid}.p_high"], -np.inf)}
    raise ValueError(f"no side data for arm {arm!r}")


def read_side(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _write(item: tuple[str, list[tuple[str, str]]]) -> tuple[str, int]:
    side = bag_side(item)
    path = mb._STATE["side_out"] / f"{item[0]}.npz"
    np.savez(path, **side)
    return item[0], int(path.stat().st_size)


def cohort_state(cfg, cohort: str) -> tuple[dict, list[tuple[str, list[tuple[str, str]]]], pd.DataFrame, list[Path]]:
    """The state of the `make_bags` functions for a cohort, its bags (from the bag store) and the inputs."""
    t, sel = cfg["trident"], cfg["selection"]
    grids = {g: v["encoders"] for g, v in t["grids"].items()}
    packed = cfg.output("packed") / cohort
    index_paths = {g: packed / f"{es[0]}_index.tsv" for g, es in grids.items()}
    index_paths[LOW] = packed / f"{mb.LOW_ENCODER}_index.tsv"
    indexes = {g: pd.read_csv(p, sep="\t", dtype={"slide": str}) for g, p in index_paths.items()}
    low = indexes[LOW]
    table_path = cfg.output("bags") / cohort / "bags.tsv"
    table = pd.read_csv(table_path, sep="\t", dtype={"bag": str, "slide": str})
    job = dict(zip(low["slide"], low["job_dir"]))
    items = [(name, [(job[sl], sl) for sl in sorted(r["slide"])]) for name, r in table.groupby("bag", sort=True)]
    fits = cohort_fits(cfg, cohort)
    fits_path = cfg.output("detector") / "fits.tsv"
    score_dir = cfg.output("detector") / "scores" / cohort
    state = {
        "cohort": cohort, "grids": grids,
        "grid_dirs": {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()},
        "trident": cfg.output("trident"), "gridmaps": cfg.output("gridmaps"), "chief": cfg.output("chief"),
        "care": cfg.output("care"),
        "expected": {g: {r.slide: int(r.stop - r.start) for r in ix.itertuples()} for g, ix in indexes.items()},
        "low_rows": {r.slide: (int(r.start), int(r.stop)) for r in low.itertuples()},
        "embedding_path": packed / f"{mb.LOW_ENCODER}.npy",
        "score_paths": {f: score_dir / f"{f}.npy" for f in fits}, "fits": fits,
        "thresholds": dict(pd.read_csv(fits_path, sep="\t")[["fit", "threshold"]].itertuples(index=False)),
        "budgets": dict(cfg["budgets"]), "k_max": int(sel["a3"]["k_max"]), "kmeans": dict(sel["a3"]["kmeans"]),
    }
    inputs = [table_path, provenance_path(cfg.output("bags") / cohort), fits_path, *index_paths.values(),
              provenance_path(state["embedding_path"]), *state["score_paths"].values(),
              provenance_path(cfg.output("chief")), provenance_path(cfg.output("care")),
              cfg.output("gridmaps") / f"{cohort}_grid_maps.tsv"]
    return state, items, table, inputs


def check_bags(cfg, cohort: str, side_dir: Path, table: pd.DataFrame, names: list[str]) -> list[str]:
    """Rebuild every stored draw of these bags from their side data; return the differences."""
    store = cfg.output("bags") / cohort
    fit_of = dict(zip(table["bag"], table["a4_fit"]))
    k_max, test_draws = int(cfg["selection"]["a3"]["k_max"]), int(cfg["seeds"]["test_draws"])
    sides = {n: read_side(side_dir / f"{n}.npz") for n in names}
    problems, checked = [], 0
    for g in cfg["trident"]["grids"]:
        for arm in mb.ARMS:
            for path in sorted((store / g / arm).glob("*.parquet")):
                budget = path.stem
                stored = pq.read_table(path, filters=[("bag", "in", names)]).to_pandas()
                for name in names:
                    side = sides[name]
                    bag = Bag(name, tuple(side["slides"]), tuple(int(n) for n in side[f"{g}.sizes"]))
                    b = dict(bag_budgets(bag.n, cfg["budgets"]))[budget]
                    data = arm_side(side, cohort, name, g, arm, budget, b, fit_of[name], k_max)
                    mine = stored[stored["bag"] == name]
                    pos = {sl: i for i, sl in enumerate(bag.slides)}
                    for d in range(draws(arm, test_draws)):
                        seed = seeds.seed("test_bag", cohort=cohort, bag=name, grid=g, arm=arm, budget=budget, draw=d)
                        got = SELECT[arm](bag, b, seed, data)
                        r = mine[mine["draw"] == d]
                        want = np.sort(bag.offsets[r["slide"].map(pos).to_numpy()] + r["row"].to_numpy())
                        checked += 1
                        if not np.array_equal(got, want):
                            problems.append(f"{cohort} {name} {g} {arm} {budget} draw {d}")
    print(f"{cohort}: {checked} stored draws of {len(names)} bags checked, {len(problems)} differ", flush=True)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohorts", nargs="+", default=["tcga_brca", "camelyon16", "camelyon17"])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--check", type=int, metavar="N", help="compare the side data of the first N bags with the bag store")
    parser.add_argument("--bags", type=int, help="only the first n bags of each cohort (a pilot; give --out)")
    parser.add_argument("--out", help="output directory (default: paths.outputs.bag_sides)")
    args = parser.parse_args(argv)
    if args.bags and not args.out:
        parser.error("a pilot with --bags needs --out, so that the output keeps its version directory")
    cfg = load_config()
    root = Path(args.out) if args.out else cfg.output("bag_sides")
    if args.check:
        problems = []
        for cohort in args.cohorts:
            _, items, table, _ = cohort_state(cfg, cohort)
            problems += check_bags(cfg, cohort, root / cohort, table, [name for name, _ in items[:args.check]])
        for p in problems[:20]:
            print(f"DIFFERS {p}")
        return 1 if problems else 0
    outs = {c: check_output(cfg, root / c) for c in args.cohorts}
    for cohort, out in outs.items():
        state, items, _, inputs = cohort_state(cfg, cohort)
        items = items[:args.bags] if args.bags else items
        out.mkdir(parents=True)
        state["side_out"] = out
        print(f"{cohort}: {len(items)} bags, {args.workers} workers", flush=True)
        total = 0
        with mp.get_context("spawn").Pool(args.workers, initializer=mb._init, initargs=(state,)) as pool:
            for i, (_, size) in enumerate(pool.imap(_write, items, chunksize=1), 1):
                total += size
                if i % 100 == 0 or i == len(items):
                    print(f"{cohort}: {i} of {len(items)} bags, {total / 2**30:.2f} GiB", flush=True)
        write_provenance(out, inputs=inputs, config_path=cfg.path,
                         extra={"step": "bag_side_data", "cohort": cohort, "bags": len(items), "fits": state["fits"],
                                "selection": dict(cfg["selection"]), "budgets": state["budgets"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
