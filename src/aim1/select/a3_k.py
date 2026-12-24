"""The number of clusters k of arm A3.

Run from the root of the repository, after `source configs/env.sh`, when the packed
caches and the grid maps of TCGA-BRCA exist:

    OMP_NUM_THREADS=1 uv run python -m aim1.select.a3_k --workers 16

A3 clusters the G256l CTransPath-CHIEF embeddings of a bag (`aim1.select.clusters`). For
each TCGA-BRCA patient bag, encoder, k in `selection.a3.k_candidates` and budget, this
script calculates the exact mean squared error of the bag mean embedding about the
all-tile mean, for A3 and for A1 (uniform random), on the grid of the encoder:

    A1: (S^2 / b)(1 - b / N)
    A3: sum_h (n_h / b)^2 (S_h^2 / n_h)(1 - n_h / N_h) + |sum_h (n_h / b - N_h / N) mu_h|^2

S^2 and S_h^2 are the tile variances of the bag and of cluster h (denominators N - 1 and
N_h - 1), summed over the embedding dimensions. Cluster h has N_h tiles and mean mu_h and
gets n_h of the b tiles (`allocate()`). The last term is the bias that the rounding of
n_h gives. The reduction is 1 - A3 / A1. It uses no labels. A bag with b = N has no
error, and no reduction.

The rule is k = min(b, `selection.a3.k_max`) for a budget of b tiles
(`clusters_for_budget()`). The candidates `selection.a3.k_candidates` are one fixed k for
every budget; they show why: a large fixed k leaves clusters without a tile at small b,
and a small one loses at large b.

Outputs, in `paths.outputs.a3_k`: reductions.parquet (one row for each bag, encoder, k
and budget), summary.tsv (each candidate k) and rule.tsv (k = min(b, k_max)): the median
and quartiles of the reduction over the bags and the share of bags in which A3 is worse
than A1, with provenance.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.select.budgets import bag_budgets
from aim1.select.clusters import CHUNK_ROWS, allocate, clusters_for_budget, kmeans, parent_or_nearest
from aim1.tiling.grid_map import read_coords
from aim1.tiling.run_trident import coords_dir_name

COHORT = "tcga_brca"
LOW = "G256l"   # the low-magnification grid that A3 clusters
LOW_ENCODER = "ctranspath"

_STATE: dict = {}


def mean_errors(sizes, sums, sq, total_sq: float, alloc, b: int) -> tuple[float, float]:
    """The mean squared errors of the A1 and A3 bag means. `sums` and `sq` are the sum and
    the sum of squared norms of the tile embeddings of each cluster, centered on the bag mean."""
    sizes = np.asarray(sizes, dtype=np.float64)
    alloc = np.asarray(alloc, dtype=np.float64)
    n = sizes.sum()
    if b >= n:
        return 0.0, 0.0
    a1 = total_sq / (n - 1) / b * (1 - b / n)
    mu = sums / np.maximum(sizes, 1)[:, None]
    var_h = np.where(sizes > 1, (sq - sizes * (mu * mu).sum(axis=1)) / np.maximum(sizes - 1, 1), 0.0)
    take = alloc > 0
    var = float(((alloc[take] / b) ** 2 * np.maximum(var_h[take], 0) / alloc[take]
                 * (1 - alloc[take] / sizes[take])).sum())
    bias = ((alloc / b - sizes / n)[:, None] * mu).sum(axis=0)
    return float(a1), var + float(bias @ bias)


def cluster_moments(array, segments, labelings: dict[int, np.ndarray]):
    """For each k: the size, centered sum and centered sum of squared norms of each cluster,
    and the centered sum of squared norms of the bag. One pass for the mean, one for the rest."""
    def chunks():
        for a, b in segments:
            for s in range(a, b, CHUNK_ROWS):
                yield np.asarray(array[s:min(s + CHUNK_ROWS, b)], dtype=np.float64)

    n = sum(b - a for a, b in segments)
    mean = sum(c.sum(axis=0) for c in chunks()) / n
    out = {k: [np.bincount(lab, minlength=lab.max() + 1), 0.0, 0.0] for k, lab in labelings.items()}
    total_sq, row = 0.0, 0
    for c in chunks():
        c -= mean
        c_sq = (c * c).sum(axis=1)
        total_sq += float(c_sq.sum())
        for k, lab in labelings.items():
            part = lab[row:row + len(c)]
            width = len(out[k][0])
            onehot = np.zeros((width, len(c)))
            onehot[part, np.arange(len(c))] = 1.0
            out[k][1] = out[k][1] + onehot @ c
            out[k][2] = out[k][2] + np.bincount(part, weights=c_sq, minlength=width)
        row += len(c)
    return {k: tuple(v) for k, v in out.items()}, total_sq


def _init(state: dict) -> None:
    _STATE.update(state)
    _STATE["arrays"] = {e: np.load(p, mmap_mode="r") for e, p in state["array_paths"].items()}


def _centers(path: Path) -> np.ndarray:
    xy, side = read_coords(path)
    return xy.astype(np.float64) + side / 2.0


def bag_rows(item: tuple[str, list[tuple[str, str]]]) -> list[dict]:
    """The errors of one bag for every encoder, budget and k: each candidate k and the k
    of the rule, k = min(b, k_max)."""
    bag, slides = item
    s = _STATE
    rows_of = s["rows"]
    low_segments = [rows_of[LOW_ENCODER][sl] for _, sl in slides]
    x_low = np.concatenate([s["arrays"][LOW_ENCODER][a:b] for a, b in low_segments]).astype(np.float64)
    labels_low: dict[int, np.ndarray] = {}

    def low_labels(k: int) -> np.ndarray:
        if k not in labels_low:
            seed = seeds.seed("a3_kmeans", cohort=COHORT, bag=bag, grid=LOW, arm="A3")
            labels_low[k] = kmeans(x_low, k, seed, **s["kmeans"])
        return labels_low[k]

    offsets = np.cumsum([0] + [b - a for a, b in low_segments])
    out = []
    for grid, encoders in s["grids"].items():
        parent = None
        if grid != LOW:
            parents = []
            for i, (job, sl) in enumerate(slides):
                with h5py.File(s["gridmaps"] / job / f"{sl}.h5") as f:
                    p = f[f"{grid}/{LOW}"][:]
                if (p < 0).any():
                    p = parent_or_nearest(p, _centers(s["coords"][grid](job, sl)), _centers(s["coords"][LOW](job, sl)))
                parents.append(p + offsets[i])
            parent = np.concatenate(parents)
        n_tiles = len(x_low) if parent is None else len(parent)
        budgets = bag_budgets(n_tiles, {"fractions": s["fractions"], "counts": s["counts"]})
        rule_k = {name: clusters_for_budget(b, s["k_max"]) for name, b in budgets}
        ks = sorted(set(s["ks"]) | set(rule_k.values()))
        labelings = {k: low_labels(k) if parent is None else low_labels(k)[parent] for k in ks}
        pairs = [(k, name, b) for k in ks for name, b in budgets if k in s["ks"] or k == rule_k[name]]
        alloc = {}
        for k, name, b in pairs:
            sizes = np.bincount(labelings[k], minlength=labelings[k].max() + 1)
            rng = seeds.rng("a3_allocation", cohort=COHORT, bag=bag, grid=grid, arm="A3", budget=name)
            alloc[k, name] = allocate(sizes, b, rng)
        for encoder in encoders:
            segments = [rows_of[encoder][sl] for _, sl in slides]
            if sum(b - a for a, b in segments) != n_tiles:
                raise ValueError(f"{bag}: {encoder} has {sum(b - a for a, b in segments)} rows, the grid map {n_tiles}")
            moments, total_sq = cluster_moments(s["arrays"][encoder], segments, labelings)
            for k, name, b in pairs:
                sizes, sums, sq = moments[k]
                a = alloc[k, name]
                a1, a3 = mean_errors(sizes, sums, sq, total_sq, a, b)
                out.append({"bag": bag, "encoder": encoder, "grid": grid, "k": k, "k_used": int((sizes > 0).sum()),
                            "candidate": k in s["ks"], "rule": k == rule_k[name], "budget": name, "N": n_tiles, "b": b,
                            "clusters_without_tiles": int(((sizes > 0) & (a == 0)).sum()),
                            "mse_a1": a1, "mse_a3": a3, "reduction": 1 - a3 / a1 if a1 > 0 else np.nan})
    return out


def summarize(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """The median and quartiles of the reduction over the bags, and the share of bags in
    which A3 has a larger error than A1. Bags with b = N are left out."""
    r = table.dropna(subset=["reduction"])
    return (r.groupby(by).agg(bags=("reduction", "size"), median=("reduction", "median"),
                              q25=("reduction", lambda v: v.quantile(0.25)), q75=("reduction", lambda v: v.quantile(0.75)),
                              worse_than_a1=("reduction", lambda v: float((v < 0).mean())),
                              median_clusters_without_tiles=("clusters_without_tiles", "median"))
            .reset_index())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bags", type=int, help="only the first n bags (a test run)")
    parser.add_argument("--out", help="output directory (default: paths.outputs.a3_k)")
    args = parser.parse_args(argv)
    cfg = load_config()
    a3 = cfg["selection"]["a3"]
    out_dir = check_output(cfg, Path(args.out) if args.out else cfg.output("a3_k"))
    t = cfg["trident"]
    grids = {g: v["encoders"] for g, v in t["grids"].items()}
    coords_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    packed = cfg.output("packed") / COHORT
    encoders = [e for es in grids.values() for e in es]

    manifest = pd.read_csv(cfg.output("manifests") / f"{COHORT}.tsv", sep="\t")
    excluded = pd.read_csv(cfg.output("qc") / "excluded_slides_v2.csv")
    excluded = set(excluded.loc[excluded["status"] == "excluded", "slide_id"])
    indexes = {e: pd.read_csv(packed / f"{e}_index.tsv", sep="\t") for e in encoders}
    rows = {e: {r.slide: (int(r.start), int(r.stop)) for r in ix.itertuples()} for e, ix in indexes.items()}
    low = indexes[LOW_ENCODER]
    low = low[~low["slide"].isin(excluded)]
    for e, ix in indexes.items():
        missing = set(low["slide"]) - set(ix["slide"])
        if missing:
            raise ValueError(f"{e}: {len(missing)} slides are not in the packed cache, for example {sorted(missing)[0]}")
    patient = dict(zip(manifest["slide_id"], manifest["patient_id"]))
    low = low.assign(bag=low["slide"].map(patient)).sort_values(["bag", "slide"])
    bags = [(bag, list(zip(r["job_dir"], r["slide"]))) for bag, r in low.groupby("bag", sort=True)]
    if args.bags:
        bags = bags[:args.bags]

    state = {
        "array_paths": {e: packed / f"{e}.npy" for e in encoders}, "rows": rows, "grids": grids,
        "ks": [int(k) for k in a3["k_candidates"]], "k_max": int(a3["k_max"]), "kmeans": dict(a3["kmeans"]),
        "fractions": list(cfg["budgets"]["fractions"]), "counts": [int(c) for c in cfg["budgets"]["counts"]],
        "gridmaps": cfg.output("gridmaps"),
        "coords": {g: _CoordsPath(cfg.output("trident"), d) for g, d in coords_dirs.items()},
    }
    print(f"{len(bags)} bags, {len(low)} slides, k = {state['ks']} and min(b, {state['k_max']}), "
          f"{args.workers} workers", flush=True)
    results = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap_unordered(bag_rows, bags, chunksize=2), 1):
            results.extend(r)
            if i % 50 == 0 or i == len(bags):
                print(f"{i} of {len(bags)} bags", flush=True)

    table = pd.DataFrame(results).sort_values(["encoder", "k", "budget", "bag"])
    summary = summarize(table[table["candidate"]], ["encoder", "grid", "k", "budget"])
    rule = summarize(table[table["rule"]], ["encoder", "grid", "budget"])
    out_dir.mkdir(parents=True)
    paths = {n: out_dir / n for n in ("reductions.parquet", "summary.tsv", "rule.tsv")}
    table.to_parquet(paths["reductions.parquet"], index=False)
    summary.to_csv(paths["summary.tsv"], sep="\t", index=False, float_format="%.6g")
    rule.to_csv(paths["rule.tsv"], sep="\t", index=False, float_format="%.6g")
    inputs = [*(packed / f"{e}_index.tsv" for e in encoders), cfg.output("manifests") / f"{COHORT}.tsv",
              cfg.output("qc") / "excluded_slides_v2.csv", cfg.output("gridmaps") / f"{COHORT}_grid_maps.tsv"]
    extra = {"step": "a3_k", "cohort": COHORT, "bags": len(bags), "k_candidates": state["ks"], "k_max": state["k_max"]}
    for p in paths.values():
        write_provenance(p, inputs=inputs, config_path=cfg.path, extra=extra)
    order = [seeds.budget(count=c) for c in state["counts"]] + [seeds.budget(fraction=f) for f in state["fractions"]]
    print("Mean over the encoders of the median reduction; fixed k:")
    print(summary.pivot_table(index="budget", columns="k", values="median").reindex(order).round(3).to_string())
    print("k = min(b, k_max):")
    print(rule.groupby("budget")[["median", "worse_than_a1"]].mean().reindex(order).round(3).to_string())
    return 0


class _CoordsPath:
    """The coordinates file of a slide on one grid (picklable for the worker processes)."""

    def __init__(self, root: Path, grid_dir: str):
        self.root, self.grid_dir = root, grid_dir

    def __call__(self, job: str, slide: str) -> Path:
        return self.root / job / self.grid_dir / "patches" / f"{slide}_patches.h5"


if __name__ == "__main__":
    sys.exit(main())
