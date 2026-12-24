"""Arm A3: k-means clusters of the low-magnification embeddings of a bag.

A3 clusters the G256l CTransPath-CHIEF embeddings of all the slides of a bag, once for
each bag and k, and draws b tiles in proportion to cluster size. A tile of another grid takes
the cluster of its G256l parent tile (`aim1.tiling.grid_map`). A tile without a parent
tile takes that of the G256l tile of the same slide whose center is nearest.

For a budget of b tiles, A3 uses k = min(b, k_max) clusters (`clusters_for_budget()`).
`kmeans()` is scikit-learn's KMeans: Lloyd's algorithm from k-means++ starts,
with the settings of `selection.a3.kmeans`. `allocate()` gives each cluster b N_h / N
tiles, rounded by the largest remainder, with ties at random.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

CHUNK_ROWS = 8192   # rows of a distance matrix or embedding array handled at a time


def _sq_dist(x: np.ndarray, x_sq: np.ndarray, centers: np.ndarray) -> np.ndarray:
    d = x_sq[:, None] - 2.0 * (x @ centers.T) + (centers * centers).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)


def kmeans(x, k: int, seed: int, max_iter: int, n_init: int, tol: float) -> np.ndarray:
    """The cluster (0 to k - 1) of each row, from scikit-learn's KMeans. Its random state
    comes from the seed rule. With k rows or fewer, each row is a cluster."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0 or k < 1:
        raise ValueError(f"k-means needs rows and k >= 1, not {n} rows and k = {k}")
    if n <= k:
        return np.arange(n, dtype=np.int64)
    state = np.random.RandomState(np.random.MT19937(seed))
    model = KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=max_iter, tol=tol,
                   algorithm="lloyd", random_state=state)
    return model.fit_predict(x).astype(np.int64)


def clusters_for_budget(b: int, k_max: int) -> int:
    """The number of clusters k of A3 for a budget of b tiles."""
    if b < 1 or k_max < 1:
        raise ValueError(f"the budget {b} and k_max {k_max} must be at least 1")
    return min(int(b), int(k_max))


def allocate(sizes, b: int, rng: np.random.Generator) -> np.ndarray:
    """Tiles for each cluster: b N_h / N, rounded by the largest remainder; ties at random.
    The counts add up to b, and no cluster gets more tiles than it has."""
    sizes = np.asarray(sizes, dtype=np.int64)
    n = int(sizes.sum())
    if not 0 <= b <= n:
        raise ValueError(f"budget {b} is not between 0 and N = {n}")
    if n == 0:
        return np.zeros_like(sizes)
    alloc, remainder = np.divmod(b * sizes, n)
    left = b - int(alloc.sum())
    order = np.lexsort((rng.random(len(sizes)), -remainder))
    alloc[order[:left]] += 1
    return alloc


def parent_or_nearest(parent, child_centers, parent_centers) -> np.ndarray:
    """The parent row of each tile of a slide; for a tile without one (-1), the row of
    the parent-grid tile whose center is nearest."""
    parent = np.asarray(parent, dtype=np.int64).copy()
    missing = np.flatnonzero(parent < 0)
    if len(missing) == 0:
        return parent
    p = np.asarray(parent_centers, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        raise ValueError("the slide has no parent-grid tile")
    c = np.asarray(child_centers, dtype=np.float64).reshape(-1, 2)[missing]
    for a in range(0, len(c), CHUNK_ROWS):
        part = c[a:a + CHUNK_ROWS]
        parent[missing[a:a + CHUNK_ROWS]] = _sq_dist(part, (part * part).sum(axis=1), p).argmin(axis=1)
    return parent
