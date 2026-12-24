"""The prediction cells and the paired patient bootstrap (Methods, "Statistical analysis").

A cell is the predictions of one task, encoder, aggregator, arm, budget, regime and split,
for a set of training seeds, pooled over the outer folds (TCGA metrics use pooled
out-of-fold predictions). `read_cell` reads it from the prediction store, from the run
keys of the folds and seeds that it is given, and stops if a file is missing. Only the
labelled patients are kept. A unit is one (seed, draw) pair; A0 has draw 0 only.

The task metric of a cell is calculated for each unit, then averaged over the units.
The bootstrap draws patients with replacement, `analysis.bootstrap_resamples` times.
A resample is a vector of patient counts, so it keeps all draws and seeds of a patient, and
the same counts score every cell of the same patients: the comparison is paired. The
counts come from `aim1.seeds`, keyed by the cohorts and the split, so every arm, budget and
encoder of a task gets the same resamples.

`weighted_auroc` gives the AUROC of the resampled patients without copying rows: a patient
drawn k times has weight k. Ties count one half, as in `metrics.auroc`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.train.registry import RunSpec


@dataclass(frozen=True)
class Cell:
    patients: np.ndarray     # (P,) patient IDs, sorted
    y: np.ndarray            # (P,) class index
    units: list              # [(seed, draw)], sorted
    scores: np.ndarray       # (U, P, C) the score of each class
    thresholds: np.ndarray   # (U, P) threshold_val of the model that scored the row
    n_tiles: np.ndarray      # (U, P) n_tiles_used
    cohorts: tuple           # the cohorts of the rows, sorted
    split: str
    folds: np.ndarray | None = None   # (P,) the outer fold of each patient's rows, if the rows have one

    @property
    def seeds(self) -> list[int]:
        return sorted({s for s, _ in self.units})


def run_keys(task: str, encoder: str, aggregator: str, arm: str, budget: str, regime: str,
             hps: dict[int, str], seed_list) -> list[str]:
    """The run keys of a cell: one for each outer fold (with its configuration) and seed."""
    return [RunSpec(task, encoder, aggregator, arm, budget, regime, int(fold), int(seed), hp).key
            for fold, hp in sorted(hps.items()) for seed in seed_list]


def read_cell(pred_dir, keys, split: str, classes) -> Cell:
    pred_dir = Path(pred_dir)
    frames = []
    for k in keys:
        path = pred_dir / f"{k}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"no predictions for the run {k}")
        frames.append(pd.read_parquet(path))
    frame = pd.concat(frames, ignore_index=True)
    return to_cell(frame[frame["split"] == split], classes)


def to_cell(frame: pd.DataFrame, classes) -> Cell:
    """The labelled rows of one split of a cell as arrays. Every unit must have the same patients."""
    splits = frame["split"].unique()
    if len(splits) != 1:
        raise ValueError(f"a cell has one split, not {list(splits)}")
    frame = frame[frame["y_true"].notna()]
    if frame.duplicated(["patient_id", "seed", "draw"]).any():
        raise ValueError("a patient has two rows for one seed and draw")
    cls = [str(c) for c in classes]
    index = {c: i for i, c in enumerate(cls)}
    units = sorted({(int(s), int(d)) for s, d in zip(frame["seed"], frame["draw"])})
    patients = np.array(sorted(frame["patient_id"].unique()))
    frame = frame.sort_values(["seed", "draw", "patient_id"])
    if len(frame) != len(units) * len(patients):
        raise ValueError("the units of a cell do not have the same patients")
    shape = (len(units), len(patients))
    labels = frame["y_true"].astype(str).map(index).to_numpy().reshape(shape)
    if np.isnan(labels.astype(float)).any() or (labels != labels[0]).any():
        raise ValueError("a label is not a class of the task, or differs between units")
    score_cols = [f"score_{c}" for c in cls]
    folds = None
    if "outer_fold" in frame.columns:
        f = frame["outer_fold"].to_numpy().reshape(shape)
        if (f != f[0]).any():
            raise ValueError("a patient has rows of two outer folds in one split")
        folds = f[0].astype(int)
    return Cell(patients=patients, y=labels[0].astype(int), units=units,
                scores=frame[score_cols].to_numpy(dtype=float).reshape(*shape, len(cls)),
                thresholds=frame["threshold_val"].to_numpy(dtype=float).reshape(shape),
                n_tiles=frame["n_tiles_used"].to_numpy().reshape(shape),
                cohorts=tuple(sorted(frame["cohort"].unique())), split=splits[0], folds=folds)


def check_paired(a: Cell, b: Cell) -> None:
    if not np.array_equal(a.patients, b.patients) or not np.array_equal(a.y, b.y):
        raise ValueError("the two cells do not have the same labelled patients")


def resample_counts(cell: Cell, resamples: int) -> np.ndarray:
    """(B, P) patient counts of the paired bootstrap; each row sums to P."""
    rng = seeds.rng("bootstrap", cohort="+".join(cell.cohorts), bag=cell.split, seed_index=0)
    n = len(cell.patients)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=resamples).astype(float)


def weighted_auroc(y, score, w) -> np.ndarray:
    """y: (P,) 0 or 1; score: (P,); w: (B, P) patient weights. The AUROC of each weight row
    (NaN if a row has no weight in one class)."""
    y, score = np.asarray(y, dtype=bool), np.asarray(score, dtype=float)
    w = np.atleast_2d(np.asarray(w, dtype=float))
    order = np.argsort(score, kind="stable")
    s = score[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(w[:, order] * y[order], starts, axis=1)
    neg = np.add.reduceat(w[:, order] * ~y[order], starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    n_pos, n_neg = pos.sum(axis=1), neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + 0.5 * neg)).sum(axis=1) / (n_pos * n_neg)


def unit_metrics(cell: Cell, w) -> np.ndarray:
    """(B, U): the task metric of each unit under each weight row (metrics.frame_metric)."""
    w = np.atleast_2d(w)
    n_classes = cell.scores.shape[2]
    out = np.empty((w.shape[0], len(cell.units)))
    for u in range(len(cell.units)):
        if n_classes == 2:
            out[:, u] = weighted_auroc(cell.y == 1, cell.scores[u, :, 1], w)
        else:
            out[:, u] = np.mean([weighted_auroc(cell.y == c, cell.scores[u, :, c], w)
                                 for c in range(n_classes)], axis=0)
    return out


def cell_metric(cell: Cell, w) -> np.ndarray:
    """(B,): the metric averaged over the units of the cell."""
    m = unit_metrics(cell, w).mean(axis=1)
    if np.isnan(m).any():
        raise ValueError("a resample has no patient of a class; the metric is not defined")
    return m


def fold_unit_metrics(cell: Cell, w) -> np.ndarray:
    """(B, U): the metric of each unit calculated in each outer fold, then averaged over the folds
    (the per-fold means, a sensitivity analysis of the pooled out-of-fold metric)."""
    if cell.folds is None:
        raise ValueError("the cell has no outer folds")
    w = np.atleast_2d(np.asarray(w, dtype=float))
    out = np.mean([unit_metrics(cell, w * (cell.folds == f)) for f in np.unique(cell.folds)], axis=0)
    if np.isnan(out).any():
        raise ValueError("a fold of a resample has no patient of a class; the per-fold metric is not defined")
    return out


def interval(values: np.ndarray, level: float) -> tuple[float, float]:
    """The two-sided percentile interval."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
