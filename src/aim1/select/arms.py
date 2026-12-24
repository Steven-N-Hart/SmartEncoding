"""The selection arms A1, A2, A3, A4, A5 and A7. `configs/aim1.yaml` (`selection`) holds
their settings.

Every arm has one interface, `select(bag, budget, seed, side_data)`. It returns the sorted
indices of b different tiles of the bag, or of all N tiles when b is N or more. A tile
index is a position in the bag order: the slides of the bag in their order, and the tiles
of each slide in the order of its coordinates file (`Bag`). The seed comes from the seed
rule (`aim1.seeds`); the arm makes its own generator from it.

- A1, uniform random: b tiles at random.
- A2, one tile per cell: each slide of the bag gets a square grid from the corner of its
  tile bounding box, with one cell side for the whole bag. `cell_side()` sets the side so
  that the number of cells that hold a tile center is closest to b. One random tile comes
  from each cell. With fewer cells than b, uniform random tiles fill the rest; with more,
  b cells are taken at random. `side_data`: `centers` (tile centers in tile
  sides of the grid) and, to skip the search, `cell_side`.
- A3, clusters: b N_h / N tiles from cluster h, rounded by the largest remainder
  (`aim1.select.clusters.allocate()`), then random tiles in each cluster.
  `side_data`: `clusters` (the cluster of each tile, for k = min(b, k_max)) and
  `allocation_seed` (seed key a3_allocation, which has no draw field).
- A4, detector: b random tiles among the flagged tiles. With fewer flagged tiles than b,
  all of them, then uniform random tiles that are not flagged. `side_data`:
  `flagged`.
- A5, CHIEF attention, and A7, CARE region weight: the b tiles with the highest score.
  Tiles with the same score, for example the tiles of one parent tile or of one CARE
  region, are in random order. A tile without a parent tile has the score -inf, so it
  comes last. `side_data`: `score`.

A1 to A4 are random arms (10 test draws); A5 and A7 are deterministic up to their
random order of ties (1 draw). A6 needs the A0 models, so it is not here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aim1.select.clusters import allocate

CELL_SEARCH_STEPS = 48   # bisection steps (on a log scale) of the A2 cell side


@dataclass(frozen=True)
class Bag:
    """The tiles of one bag on one grid. `sizes` gives the tiles of each slide."""
    name: str
    slides: tuple[str, ...]
    sizes: tuple[int, ...]

    def __post_init__(self):
        if len(self.slides) != len(self.sizes) or not self.slides:
            raise ValueError(f"{self.name}: give one size for each slide, and at least one slide")

    @property
    def n(self) -> int:
        return int(sum(self.sizes))

    @property
    def offsets(self) -> np.ndarray:
        return np.cumsum([0, *self.sizes])

    def slide_of(self) -> np.ndarray:
        """The position of the slide of each tile."""
        return np.repeat(np.arange(len(self.sizes)), self.sizes)

    def locate(self, indices) -> tuple[np.ndarray, np.ndarray]:
        """The slide position and the row in that slide's coordinates file of each index."""
        indices = np.asarray(indices, dtype=np.int64)
        slide = np.searchsorted(self.offsets, indices, side="right") - 1
        return slide, indices - self.offsets[slide]


def _check(bag: Bag, budget: int) -> int:
    if budget < 1:
        raise ValueError(f"{bag.name}: the budget {budget} must be at least 1")
    return min(int(budget), bag.n)


def _side(bag: Bag, side_data: dict, name: str) -> np.ndarray:
    value = np.asarray(side_data[name])
    if len(value) != bag.n:
        raise ValueError(f"{bag.name}: {name} has {len(value)} values, not one for each of {bag.n} tiles")
    return value


def a1(bag: Bag, budget: int, seed: int, side_data: dict | None = None) -> np.ndarray:
    """A1: b tiles at random."""
    b = _check(bag, budget)
    return np.sort(np.random.default_rng(seed).choice(bag.n, size=b, replace=False))


def _fill(chosen: np.ndarray, n: int, b: int, rng: np.random.Generator) -> np.ndarray:
    """The chosen tiles and b - len(chosen) uniform random tiles from the others."""
    rest = np.setdiff1d(np.arange(n), chosen, assume_unique=True)
    return np.sort(np.concatenate([chosen, rng.choice(rest, size=b - len(chosen), replace=False)]))


def _from_corner(centers: np.ndarray, slide: np.ndarray) -> np.ndarray:
    """Tile centers from the corner of the tile bounding box of their slide."""
    corner = np.full((slide.max() + 1, 2), np.inf)
    np.minimum.at(corner, slide, centers - 0.5)
    return centers - corner[slide]


def _cells(rel: np.ndarray, slide: np.ndarray, side: float) -> np.ndarray:
    """The cell (0 to cells - 1) of each tile: one grid for each slide, with cells of this side."""
    cell = np.floor(rel / side).astype(np.int64)
    m = int(cell.max()) + 1
    return np.unique((slide.astype(np.int64) * m + cell[:, 0]) * m + cell[:, 1], return_inverse=True)[1].reshape(-1)


def cell_side(bag: Bag, centers, b: int) -> float:
    """The A2 cell side, in tile sides, at which the number of cells that hold a tile is
    closest to b; ties go to the smaller side (more cells). A side of 1 puts each tile in a
    cell of its own; a side larger than every slide puts each slide in one cell."""
    slide = bag.slide_of()
    rel = _from_corner(np.asarray(centers, dtype=np.float64), slide)
    b = _check(bag, b)

    def count(side: float) -> int:
        return int(_cells(rel, slide, side).max()) + 1

    lo, hi = 1.0, float(rel.max()) + 1.0
    if count(lo) <= b:
        return lo
    if count(hi) >= b:
        return hi
    for _ in range(CELL_SEARCH_STEPS):   # count(lo) > b >= count(hi)
        mid = float(np.sqrt(lo * hi))
        if count(mid) > b:
            lo = mid
        else:
            hi = mid
    return lo if count(lo) - b <= b - count(hi) else hi


def cell_count(bag: Bag, centers, side: float) -> int:
    """The number of A2 cells of this side that hold a tile."""
    slide = bag.slide_of()
    return int(_cells(_from_corner(np.asarray(centers, dtype=np.float64), slide), slide, side).max()) + 1


def a2(bag: Bag, budget: int, seed: int, side_data: dict) -> np.ndarray:
    """A2: one random tile from each cell of a square grid with about b cells."""
    b = _check(bag, budget)
    rng = np.random.default_rng(seed)
    if b == bag.n:
        return np.arange(bag.n)
    centers = _side(bag, side_data, "centers").astype(np.float64)
    side = side_data.get("cell_side")
    side = cell_side(bag, centers, b) if side is None else float(side)
    cell = _cells(_from_corner(centers, bag.slide_of()), bag.slide_of(), side)
    order = np.lexsort((rng.random(bag.n), cell))
    first = order[np.r_[True, np.diff(cell[order]) != 0]]   # one random tile of each cell
    if len(first) > b:
        return np.sort(rng.choice(first, size=b, replace=False))
    return _fill(first, bag.n, b, rng)


def a3(bag: Bag, budget: int, seed: int, side_data: dict) -> np.ndarray:
    """A3: tiles from each cluster in proportion to its size, at random within it."""
    b = _check(bag, budget)
    clusters = _side(bag, side_data, "clusters").astype(np.int64)
    sizes = np.bincount(clusters)
    alloc = allocate(sizes, b, np.random.default_rng(side_data["allocation_seed"]))
    order = np.lexsort((np.random.default_rng(seed).random(bag.n), clusters))
    rank = np.arange(bag.n) - np.repeat(np.cumsum(sizes) - sizes, sizes)   # position within its cluster
    return np.sort(order[rank < alloc[clusters[order]]])


def a4(bag: Bag, budget: int, seed: int, side_data: dict) -> np.ndarray:
    """A4: random flagged tiles; with fewer than b flagged, all of them and uniform random tiles."""
    b = _check(bag, budget)
    rng = np.random.default_rng(seed)
    flagged = np.flatnonzero(_side(bag, side_data, "flagged").astype(bool))
    if len(flagged) >= b:
        return np.sort(rng.choice(flagged, size=b, replace=False))
    return _fill(flagged, bag.n, b, rng)


def top_score(bag: Bag, budget: int, seed: int, side_data: dict) -> np.ndarray:
    """A5 and A7: the b tiles with the highest score; ties in random order."""
    b = _check(bag, budget)
    score = _side(bag, side_data, "score").astype(np.float64)
    if np.isnan(score).any():
        raise ValueError(f"{bag.name}: a score is NaN")
    order = np.lexsort((np.random.default_rng(seed).random(bag.n), -score))
    return np.sort(order[:b])


SELECT = {"A1": a1, "A2": a2, "A3": a3, "A4": a4, "A5": top_score, "A7": top_score}
RANDOM_ARMS = ("A1", "A2", "A3", "A4")


def draws(arm: str, test_draws: int) -> int:
    """The test draws of an arm: `seeds.test_draws` for a random arm, 1 otherwise."""
    if arm not in SELECT:
        raise ValueError(f"unknown arm {arm!r}")
    return int(test_draws) if arm in RANDOM_ARMS else 1
