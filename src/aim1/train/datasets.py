"""The bags of a task, from the packed caches and the bag index store.

A bag is a patient on TCGA-BRCA and a slide on CAMELYON. Its tiles are those of
its slides in sorted order, and of each slide in the order of its coordinates file, as in
`aim1.select.make_bags`. A tile index is a position in that order. The packed row of a tile
is the `start` of its slide in `<encoder>_index.tsv` plus its row in the slide.

The splits of outer fold k: the bags of fold k are the test bags, the bags of
fold (k + 1) mod K are the inner-validation bags, and the other bags train the model.
K is `splits.tcga_folds` on TCGA-BRCA and the number of `splits.camelyon_groups` on CAMELYON.
Training and validation use labelled bags only; the test split has every bag with a slide,
also bags without a label for the task.

    bags, features = load_task(cfg, "T2", "ctranspath")
    x = embed(features, bag)                    # every tile of the bag
    x = embed(features, bag, indices)           # the tiles at these bag positions
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aim1 import seeds
from aim1.select.arms import SELECT, Bag
from aim1.select.budgets import bag_budgets

SPLITS = ("train", "inner_val", "outer_test")


@dataclass(frozen=True)
class TaskBag:
    """One bag of a task on one grid. `y` is the class index, or None without a label."""
    cohort: str
    name: str
    slides: tuple[str, ...]
    sizes: tuple[int, ...]
    starts: tuple[int, ...]
    outer_fold: int
    y: int | None

    @property
    def n(self) -> int:
        return int(sum(self.sizes))

    @property
    def bag(self) -> Bag:
        return Bag(self.name, self.slides, self.sizes)

    def rows(self, indices=None) -> np.ndarray:
        """The packed rows of the tiles at these bag positions (default: every tile)."""
        if indices is None:
            return np.concatenate([np.arange(s, s + n) for s, n in zip(self.starts, self.sizes)])
        slide, row = self.bag.locate(indices)
        return np.asarray(self.starts, dtype=np.int64)[slide] + row


def embed(features: dict[str, np.ndarray], bag: TaskBag, indices=None) -> np.ndarray:
    """The embeddings (float32) of the tiles of a bag, in bag order."""
    x = features[bag.cohort]
    if indices is None:
        return np.concatenate([np.asarray(x[s:s + n]) for s, n in zip(bag.starts, bag.sizes)]).astype(np.float32)
    rows = bag.rows(indices)
    order = np.argsort(rows, kind="stable")   # read the memory map in row order
    out = np.empty((len(rows), x.shape[1]), dtype=np.float32)
    out[order] = x[rows[order]]
    return out


def split_of(fold: int, outer_fold: int, n_folds: int) -> str:
    """The split of a bag of `fold` in outer fold `outer_fold`."""
    if fold == outer_fold:
        return "outer_test"
    if fold == (outer_fold + 1) % n_folds:
        return "inner_val"
    return "train"


def n_folds(cfg, cohorts) -> int:
    if list(cohorts) == ["tcga_brca"]:
        return int(cfg["splits"]["tcga_folds"])
    if set(cohorts) <= {"camelyon16", "camelyon17"}:
        return len(cfg["splits"]["camelyon_groups"])
    raise ValueError(f"no fold map for the cohorts {cohorts}")


def task_splits(bags: list[TaskBag], outer_fold: int, folds: int) -> dict[str, list[TaskBag]]:
    """The bags of each split of an outer fold: labelled bags for training and validation, every bag for the test."""
    out = {s: [] for s in SPLITS}
    for b in bags:
        s = split_of(b.outer_fold, outer_fold, folds)
        if s == "outer_test" or b.y is not None:
            out[s].append(b)
    return out


def class_index(value, classes) -> int | None:
    """The position of a label in the task's classes, or None for a missing label."""
    if value is None or pd.isna(value):
        return None
    for i, c in enumerate(classes):
        if str(c) == str(value):
            return i
    raise ValueError(f"label {value!r} is not one of the classes {classes}")


def grid_of(cfg, encoder: str) -> str:
    for g, v in cfg["trident"]["grids"].items():
        if encoder in v["encoders"]:
            return g
    raise ValueError(f"no grid has the encoder {encoder!r}")


def build_bags(bag_table: pd.DataFrame, index: pd.DataFrame, labels: dict[str, object], classes,
               cohort: str, grid: str) -> list[TaskBag]:
    """The bags of one cohort: `bag_table` is the bag store's bags.tsv, `index` the packed index."""
    start = dict(zip(index["slide"].astype(str), index["start"].astype(int)))
    size = dict(zip(index["slide"].astype(str), (index["stop"] - index["start"]).astype(int)))
    out = []
    for name, r in bag_table.sort_values(["bag", "slide"]).groupby("bag", sort=True):
        slides = tuple(r["slide"].astype(str))
        missing = [s for s in slides if s not in start]
        if missing:
            raise ValueError(f"{cohort} {name}: {missing[0]} is not in the packed cache")
        sizes = tuple(size[s] for s in slides)
        expected = tuple(int(n) for n in r[f"N_{grid}"])
        if sizes != expected:
            raise ValueError(f"{cohort} {name}: the packed cache has {sizes} {grid} tiles, the bag store {expected}")
        folds = set(r["outer_fold"].astype(int))
        if len(folds) != 1:
            raise ValueError(f"{cohort} {name}: the slides of the bag are in folds {sorted(folds)}")
        out.append(TaskBag(cohort, str(name), slides, sizes, tuple(start[s] for s in slides), folds.pop(),
                           class_index(labels.get(str(name)), classes)))
    return out


def load_task(cfg, task: str, encoder: str) -> tuple[list[TaskBag], dict[str, np.ndarray]]:
    """The bags of a task for one encoder, and the packed cache of each cohort (memory maps)."""
    spec = cfg["training"]["tasks"][task]
    grid = grid_of(cfg, encoder)
    bags, features = [], {}
    for cohort in spec["cohorts"]:
        lt = cfg["training"]["label_tables"][cohort]
        labels = pd.read_parquet(cfg.output("labels") / lt["file"])
        if "cohort" in labels.columns:
            labels = labels[labels["cohort"] == cohort]
        labels = dict(zip(labels[lt["key"]].astype(str), labels[task]))
        packed = cfg.output("packed") / cohort
        index = pd.read_csv(packed / f"{encoder}_index.tsv", sep="\t", dtype={"slide": str})
        table = pd.read_csv(cfg.output("bags") / cohort / "bags.tsv", sep="\t", dtype={"bag": str, "slide": str})
        bags += build_bags(table, index, labels, spec["classes"], cohort, grid)
        features[cohort] = np.load(packed / f"{encoder}.npy", mmap_mode="r")
    return bags, features


def budget_tiles(bag: TaskBag, budget: str, budgets: dict) -> int:
    """b for a budget name (`seeds.budget()`) of a bag."""
    return dict(bag_budgets(bag.n, budgets))[budget]


def train_draw(bag: TaskBag, arm: str, budget: str, budgets: dict, grid: str, epoch: int, seed_index: int,
               side: Callable[[int], dict] | None = None) -> np.ndarray:
    """The tiles of a training bag in one epoch of the primary regime: a new draw by the
    seed rule, key train_bag|cohort|bag|grid|arm|budget|-|epoch|seed_index. `side(b)` gives
    the side data of the arm for b tiles (`aim1.select.side_data.arm_side`); A1 needs none."""
    if arm not in SELECT:
        raise NotImplementedError(f"no training draws for {arm}")
    b = budget_tiles(bag, budget, budgets)
    if arm != "A1" and side is None:
        raise ValueError(f"the training draws of {arm} need the side data of the bag")
    s = seeds.seed("train_bag", cohort=bag.cohort, bag=bag.name, grid=grid, arm=arm, budget=budget,
                   epoch=epoch, seed_index=seed_index)
    return SELECT[arm](bag.bag, b, s, {} if arm == "A1" else side(b))


def stored_draws(path, bags: list[TaskBag]) -> dict[tuple[str, int], np.ndarray]:
    """The stored test bags (`<grid>/<arm>/<budget>.parquet`) of these bags of one cohort:
    the tile indices of each (bag, draw), in bag order."""
    by_name = {b.name: b for b in bags}
    if not by_name:
        return {}
    t = pq.read_table(path, filters=[("bag", "in", list(by_name))]).to_pandas()
    out = {}
    for (name, draw), r in t.groupby(["bag", "draw"], sort=True):
        b = by_name[name]
        pos = {s: i for i, s in enumerate(b.slides)}
        offsets = b.bag.offsets
        idx = offsets[r["slide"].map(pos).to_numpy()] + r["row"].to_numpy()
        out[(name, int(draw))] = np.sort(idx)
    missing = sorted(set(by_name) - {n for n, _ in out})
    if missing:
        raise ValueError(f"{path}: no stored draw for {len(missing)} bags, for example {missing[0]}")
    return out
