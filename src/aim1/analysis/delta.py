"""Δ, the difference between a sparse cell and its A0 cell (Methods, main text Table 2).

Δ = M(sparse) - M(A0), where each M is the task metric averaged over the seeds and draws of
the cell. Both cells must have the same labelled patients. The 95 % interval is
the percentile interval of the paired patient bootstrap (`aim1.analysis.bootstrap`).

The resamples keep the trained models fixed, so they do not vary the training seeds. With
`analysis.seed_variance_in_interval`, each resample of Δ therefore adds a normal draw
whose variance is the seed variance of the two cells (`seed_variance`), and the interval and
`p_ni` include it. The standard normal draws come from `aim1.seeds`, keyed by the cohorts and
the split like the resamples. If a cell has one seed, no draw is added and `seed_se` is NaN.

- Non-inferior: the lower bound of Δ is above -δ (`design_choices.ni_margin`).
- `p_ni`: the share of resamples with Δ at or below -δ. It is the one-sided bootstrap p-value
  of non-inferiority, for the Holm sensitivity analysis.
- `single_draw_p10`: one single-draw Δ is M(seed s, draw d) - M(A0); the value is the
  `analysis.single_draw_percentile` percentile over all seeds and draws of the sparse cell.
- `a0_sd_seed`: the seed-to-seed standard deviation of the A0 metric.
- `boot_se`: the standard error of Δ from the patient resamples alone; `seed_se`: the square root
  of the seed variance of the two cells.
- `median_tiles`: the median number of tiles of the sparse bags (Supplementary Table 6).

`per_fold_delta` is the sensitivity analysis of the per-fold means (Methods): the
metric of each unit is calculated in each outer fold and averaged over the folds, then Δ, its
interval (the same resamples and seed term) and its verdict follow as above.
"""
from __future__ import annotations

import numpy as np

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import (Cell, cell_metric, check_paired, fold_unit_metrics, interval, resample_counts,
                                     unit_metrics)


def a0_summary(a0: Cell, cfg, counts: np.ndarray | None = None) -> dict:
    """The A0 metric with its interval and the seed-to-seed SD."""
    a = cfg["analysis"]
    counts = resample_counts(a0, int(a["bootstrap_resamples"])) if counts is None else counts
    ones = np.ones(len(a0.patients))
    per_seed = unit_metrics(a0, ones)[0]
    low, high = interval(cell_metric(a0, counts), float(a["ci_level"]))
    return {"m_a0": float(cell_metric(a0, ones)[0]), "a0_low": low, "a0_high": high,
            "a0_sd_seed": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"),
            "a0_seeds": len(a0.seeds), "n_patients": len(a0.patients)}


def seed_variance(cell: Cell, per_unit: np.ndarray | None = None) -> float:
    """The variance of the cell metric over training seeds: the sample variance of the metric of each
    seed (averaged over its draws), divided by the number of seeds. NaN for a cell of one seed.
    `per_unit` gives the metric of each unit (default: the pooled metric)."""
    per_unit = unit_metrics(cell, np.ones(len(cell.patients)))[0] if per_unit is None else per_unit
    unit_seed = np.array([s for s, _ in cell.units])
    per_seed = np.array([per_unit[unit_seed == s].mean() for s in cell.seeds])
    return float(np.var(per_seed, ddof=1) / len(per_seed)) if len(per_seed) > 1 else float("nan")


def with_seed_term(patient_boot: np.ndarray, var_seed: float, a0: Cell, cfg) -> np.ndarray:
    """The resamples of Δ with the seed term (unchanged without it, or with a cell of one seed)."""
    if not cfg["analysis"]["seed_variance_in_interval"] or not np.isfinite(var_seed):
        return patient_boot
    z = seed_rule.rng("seed_variance", cohort="+".join(a0.cohorts), bag=a0.split, seed_index=0)
    return patient_boot + np.sqrt(var_seed) * z.standard_normal(len(patient_boot))


def delta(a0: Cell, sparse: Cell, cfg, counts: np.ndarray | None = None) -> dict:
    """Δ of one sparse cell against its A0 cell, with the bootstrap interval and verdict."""
    check_paired(a0, sparse)
    a = cfg["analysis"]
    margin = float(cfg["design_choices"]["ni_margin"])
    counts = resample_counts(a0, int(a["bootstrap_resamples"])) if counts is None else counts
    ones = np.ones(len(a0.patients))
    m_a0, m_sparse = cell_metric(a0, ones)[0], cell_metric(sparse, ones)[0]
    patient_boot = cell_metric(sparse, counts) - cell_metric(a0, counts)
    var_seed = seed_variance(sparse) + seed_variance(a0)
    boot = with_seed_term(patient_boot, var_seed, a0, cfg)
    low, high = interval(boot, float(a["ci_level"]))
    single = unit_metrics(sparse, ones)[0] - m_a0
    return {"m_sparse": float(m_sparse), "delta": float(m_sparse - m_a0), "delta_low": low, "delta_high": high,
            "ni": bool(low > -margin), "p_ni": float(np.mean(boot <= -margin)),
            "single_draw_p10": float(np.percentile(single, float(a["single_draw_percentile"]))),
            "sparse_seeds": len(sparse.seeds), "sparse_units": len(sparse.units),
            "median_tiles": float(np.median(sparse.n_tiles)), "resamples": len(counts), "margin": margin,
            "boot_se": float(np.std(patient_boot, ddof=1)), "seed_se": float(np.sqrt(var_seed))}


def per_fold_delta(a0: Cell, sparse: Cell, cfg, counts: np.ndarray | None = None) -> dict:
    """Δ of the per-fold means, with the same resamples, seed term and margin as `delta`."""
    check_paired(a0, sparse)
    a = cfg["analysis"]
    margin = float(cfg["design_choices"]["ni_margin"])
    counts = resample_counts(a0, int(a["bootstrap_resamples"])) if counts is None else counts
    ones = np.ones(len(a0.patients))
    m0, m1 = fold_unit_metrics(a0, ones)[0], fold_unit_metrics(sparse, ones)[0]
    patient_boot = fold_unit_metrics(sparse, counts).mean(axis=1) - fold_unit_metrics(a0, counts).mean(axis=1)
    boot = with_seed_term(patient_boot, seed_variance(sparse, m1) + seed_variance(a0, m0), a0, cfg)
    low, high = interval(boot, float(a["ci_level"]))
    return {"delta_pf": float(m1.mean() - m0.mean()), "delta_pf_low": low, "delta_pf_high": high,
            "ni_pf": bool(low > -margin)}
