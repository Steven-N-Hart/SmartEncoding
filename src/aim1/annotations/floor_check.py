"""The floor check: uniform random samples against the exact sampling floor.

Run from the root of the repository, after `source configs/env.sh`, when
`aim1.annotations.camelyon` has written the lesion tiles:

    uv run python -m aim1.annotations.floor_check

For each positive CAMELYON slide with exhaustive contours, each grid and each fraction
budget (`budgets.fractions`, b = ceil(phi * N)):

- The exact floor is the hypergeometric hit probability of b uniform random tiles,
  from the slide's N and its lesion tiles L in `camelyon_tile_labels.parquet`
  (`aim1.floor.p_hit_count`; main text, "A sampling floor for random tile selection").
- The observed hit rate: `annotations.floor_check.draws` uniform random orders of the N
  tiles are drawn with the seed rule. The sample of a budget is the first b tiles of an
  order. A sample hits when one of its tiles has its center inside a lesion polygon and
  outside every exclusion polygon. This test reads the XML polygons and the Trident
  coordinates again, apart from the label code, so a contour offset or a wrong level or
  grid in the labels makes the hit rate differ from the floor.

A slide, grid and budget fails when its hit count is above the floor plus the sampling
error: the one-sided binomial tail is below `alpha` divided by the number of slide and
budget pairs of the grid (Bonferroni). The check passes on a grid when no pair fails.

Output: `paths.outputs.qc`/floor_check.tsv, with provenance. The exit status is 1 if a
grid fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from shapely import contains_xy, prepare

from aim1 import seeds
from aim1.annotations.asap import read_asap
from aim1.annotations.camelyon import LESION_TABLE, read_coords
from aim1.config import load_config
from aim1.floor import p_hit_count
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.select.budgets import budget_tiles
from aim1.tiling.run_trident import coords_dir_name

CHUNK_VALUES = 4_000_000   # tile positions permuted at a time


def exact_floor(n: int, lesion: int, fractions) -> np.ndarray:
    """The hit probability of each budget; exactly 0 without lesion tiles."""
    if lesion == 0:
        return np.zeros(len(fractions))
    return np.asarray(p_hit_count(n, lesion, budget_tiles(n, fractions)), dtype=float)


def observed_hits(member: np.ndarray, budgets, draws: int, rng: np.random.Generator) -> np.ndarray:
    """For each budget b, the number of random orders whose first b tiles include a member tile."""
    member, budgets = np.asarray(member, dtype=bool), np.asarray(budgets)
    hits = np.zeros(len(budgets), dtype=int)
    n = len(member)
    if not member.any():
        return hits
    done, per_chunk = 0, max(1, CHUNK_VALUES // n)
    while done < draws:
        k = min(per_chunk, draws - done)
        orders = rng.permuted(np.tile(np.arange(n), (k, 1)), axis=1)
        first = member[orders].argmax(axis=1)          # position of the first member tile in each order
        hits += (first[:, None] < budgets[None, :]).sum(axis=0)
        done += k
    return hits


def above_floor(hits: np.ndarray, draws: int, floor: np.ndarray, alpha: float) -> np.ndarray:
    """True where P(X >= hits) under the floor is below alpha (one-sided binomial tail)."""
    return binom.sf(np.asarray(hits) - 1, draws, np.asarray(floor)) < alpha


def polygon_member(coords: np.ndarray, side: float, groups: dict, lesion_group: str, exclusion_group: str) -> np.ndarray:
    """Tile centers inside a lesion polygon and outside every exclusion polygon, polygon by polygon."""
    x, y = coords[:, 0] + side / 2, coords[:, 1] + side / 2
    inside = np.zeros(len(coords), dtype=bool)
    for p in groups.get(lesion_group, []):
        prepare(p)
        inside |= contains_xy(p, x, y)
    for p in groups.get(exclusion_group, []):
        prepare(p)
        inside &= ~contains_xy(p, x, y)
    return inside


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    cfg = load_config()
    a, f, t = cfg["annotations"]["camelyon"], cfg["annotations"]["floor_check"], cfg["trident"]
    fractions = cfg["budgets"]["fractions"]
    out = check_output(cfg, cfg.output("qc") / "floor_check.tsv")
    lesions_path = cfg.output("annotations") / LESION_TABLE
    labels_path = cfg.output("annotations") / "camelyon_tile_labels.parquet"
    lesions = pd.read_csv(lesions_path, sep="\t")
    labels = pd.read_parquet(labels_path)
    L = labels.groupby(["cohort", "slide", "grid"]).size().to_dict()
    xml_dirs = {"camelyon16": Path(cfg["cohorts"]["camelyon16"]["annotation_dir"]),
                "camelyon17": Path(a["camelyon17_annotation_dir"])}
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    root = cfg.output("trident")

    rows = []
    for r in lesions[lesions["exhaustive"]].itertuples():
        groups = read_asap(xml_dirs[r.cohort] / f"{r.slide}.xml")
        for g, d in grid_dirs.items():
            coords, side = read_coords(root / r.job_dir / d / "patches" / f"{r.slide}_patches.h5")
            member = polygon_member(coords, side, groups, a["lesion_group"], a["exclusion_group"])
            n, lesion = len(coords), L.get((r.cohort, r.slide, g), 0)
            budgets = budget_tiles(n, fractions)
            rng = seeds.rng("floor_check", cohort=r.cohort, bag=r.slide, grid=g, arm="A1")
            hits = observed_hits(member, budgets, f["draws"], rng)
            floor = exact_floor(n, lesion, fractions)
            for phi, b, h, p in zip(fractions, budgets, hits, floor):
                rows.append({"cohort": r.cohort, "slide": r.slide, "grid": g, "fraction": phi, "N": n, "L": lesion,
                             "L_polygons": int(member.sum()), "b": int(b), "floor": p, "hits": int(h),
                             "hit_rate": h / f["draws"], "size_stratum": r.size_stratum})

    table = pd.DataFrame(rows)
    tests = table.groupby("grid")["slide"].transform("size")
    table["above_floor"] = above_floor(table["hits"], f["draws"], table["floor"], f["alpha"] / tests)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    write_provenance(out, inputs=[lesions_path, labels_path], config_path=cfg.path,
                     extra={"step": "floor_check", "floor_check": f, "fractions": fractions})
    summary = table.groupby("grid", sort=False).agg(
        pairs=("slide", "size"), above_floor=("above_floor", "sum"),
        mean_rate_minus_floor=("hit_rate", lambda s: float((s - table.loc[s.index, "floor"]).mean())),
        L_mismatch=("L", lambda s: int((s != table.loc[s.index, "L_polygons"]).sum())))
    print(summary.to_string())
    failed = [g for g, s in summary.iterrows() if s["above_floor"]]
    print(f"Floor check {'fails on ' + ', '.join(failed) if failed else 'passes on all four grids'}. Table: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
