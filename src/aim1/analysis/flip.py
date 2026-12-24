"""The flip rate F (Methods; main text Table 2; Supplementary Note 1 and Supplementary Table 5).

F is the share of patients whose sparse decision differs from the exhaustive decision. A
sparse decision at seed s and draw d is compared with the A0 decision of seed s
(`analysis.flip_pairs`), on the labelled patients of Δ, and F is the mean over the seeds
and draws of the sparse cell.

- Binary task: the decision is score_1 >= t. Both decisions use t, the inner-validation
  threshold of the A0 model of seed s. `threshold="own"` gives the sparse
  decision the sparse model's own threshold, a sensitivity analysis.
- Multi-class task (T5): the decision is the class with the highest score.

The interval comes from the same paired patient bootstrap as Δ.
"""
from __future__ import annotations

import numpy as np

from aim1.analysis.bootstrap import Cell, check_paired, interval, resample_counts


def decisions(cell: Cell, thresholds: np.ndarray) -> np.ndarray:
    """(U, P) class decisions; `thresholds` is (U, P) and is used for a binary task only."""
    if cell.scores.shape[2] == 2:
        return (cell.scores[:, :, 1] >= thresholds).astype(int)
    return np.argmax(cell.scores, axis=2)


def flips(a0: Cell, sparse: Cell, threshold: str = "a0") -> np.ndarray:
    """(U, P): 1 where the sparse decision of a unit differs from the A0 decision of its seed."""
    check_paired(a0, sparse)
    if threshold not in ("a0", "own"):
        raise ValueError(f"threshold is 'a0' or 'own', not {threshold!r}")
    a0_unit = {s: u for u, (s, d) in enumerate(a0.units)}
    if len(a0_unit) != len(a0.units):
        raise ValueError("an A0 cell has one draw for each seed")
    missing = sorted(set(sparse.seeds) - set(a0_unit))
    if missing:
        raise ValueError(f"no A0 model for the seeds {missing}")
    rows = [a0_unit[s] for s, _ in sparse.units]
    a0_thr = a0.thresholds[rows]
    exhaustive = decisions(a0, a0.thresholds)[rows]
    chosen = decisions(sparse, a0_thr if threshold == "a0" else sparse.thresholds)
    return (chosen != exhaustive).astype(float)


def flip_rate(a0: Cell, sparse: Cell, cfg, threshold: str = "a0", counts: np.ndarray | None = None) -> dict:
    f = flips(a0, sparse, threshold)
    a = cfg["analysis"]
    counts = resample_counts(a0, int(a["bootstrap_resamples"])) if counts is None else counts
    boot = (counts @ f.T).mean(axis=1) / counts.sum(axis=1)
    low, high = interval(boot, float(a["ci_level"]))
    return {"flip_rate": float(f.mean()), "flip_low": low, "flip_high": high, "flip_threshold": threshold}
