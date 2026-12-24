"""The power to show non-inferiority, for the planning figure (Supplementary Fig. 1) and for
each task and cohort that the study scores.

Run from the root of the repository, after `source configs/env.sh`, when `aim1.analysis.power_r` has
written `power_r.tsv` and the external labels exist:

    uv run python -m aim1.analysis.power --power-r $W/analysis/v1/power_r/power_r.tsv --out $W/analysis/v1/power

For each task in `power_r.tsv` and each cohort that scores it (`analysis.external_tasks`, and the
TCGA-BRCA pooled out-of-fold predictions), it uses the number of labelled patients of the cohort,
the A0 inner-validation metric of the task and the measured r of the task. The true difference is
zero, the one-sided alpha is half of `1 - analysis.ci_level`, and the margin is
`design_choices.ni_margin`.

- A binary task: Hanley and McNeil (1982, formulas 1 and 2) for the standard error of one AUROC,
  with the positive class (label 1) as the abnormal class; the paired standard error is
  SE * sqrt(2 (1 - r)) (1983). `power_binary` and `n_needed` give the power and the patients
  needed.
- T5 (PAM50, the macro AUROC): the formula does not apply. `simulate_macro` draws datasets with
  the real class counts from a binormal model whose one-against-the-rest AUROC is the A0 metric,
  scores them with a second model whose noise is correlated with that of the first (the
  correlation of the noise is set so that the AUROC estimates have the measured r), and counts the
  datasets in which the lower bound of the paired patient bootstrap of the difference is above the
  margin (the rule of the analysis). The scores of the classes have independent noise, so the macro
  AUROC averages nearly independent estimates; the real scores of the classes may be more alike
  and the standard error larger. Every row therefore also has `power_measured_se`: the power
  from the bootstrap SE of the difference that `power_r.tsv` has for TCGA-BRCA, scaled by
  sqrt(n of TCGA-BRCA / n of the cohort), with the normal approximation. If the two powers of T5
  differ, report the lower one.

The cohorts' r is the r of `power_r.tsv`, measured on TCGA-BRCA inner validation; the AUROC of the task
is its A0 inner-validation value. Both are planning values for the external cohorts.

The seed term (`analysis.seed_variance_in_interval`): the interval of Δ includes the
variation between training seeds (`aim1.analysis.delta`), so the power does too. The seed variance
of Δ at the primary endpoint is SD² (1 / A0 seeds + 1 / A1 seeds), with SD the A0 seed-to-seed SD
that `power_r.tsv` reports for the task, on its n_ref patients. In a cohort of n patients it is scaled
by n_ref / n, like the patient term: the seed noise of an AUROC grows in a small cohort. Every power
adds it: the Hanley-McNeil SE, the measured SE and the simulation, in which each dataset gets one seed
shift of Δ and each resample one more seed draw, as in the analysis.
`seed_se` is the square root of the seed variance in the cohort.
"""
from __future__ import annotations

import argparse
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import weighted_auroc
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import class_index

POSITIVE = 1
COLUMNS = ["task", "cohort", "classes", "n_patients", "class_counts", "smaller_class_share", "auroc", "r", "margin",
           "method", "power", "power_mc_se", "power_measured_se", "n_needed", "se_delta", "seed_se"]


def se_auc(auc: float, n_pos, n_neg) -> np.ndarray:
    """Hanley and McNeil (1982): the standard error of one AUROC."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return np.sqrt(var)


def se_paired(se, r):
    """The standard error of the difference of two AUROC estimates with the same standard error (1983)."""
    return se * np.sqrt(2 * (1 - r))


def power_binary(auc: float, n, prevalence: float, r: float, margin: float, alpha: float, seed_var: float = 0.0,
                 n_ref: float = 1.0):
    """Power of the one-sided test of non-inferiority with a true difference of zero. `seed_var` is the
    seed variance of the difference on `n_ref` patients; it is scaled to n."""
    se = np.sqrt(se_paired(se_auc(auc, prevalence * n, (1 - prevalence) * n), r) ** 2 + seed_var * n_ref / n)
    return norm.cdf(margin / se - norm.ppf(1 - alpha))


def n_needed(target: float, auc: float, prevalence: float, r: float, margin: float, alpha: float,
             seed_var: float = 0.0, n_ref: float = 1.0) -> float:
    """The number of patients with the power `target`."""
    return float(brentq(lambda n: power_binary(auc, n, prevalence, r, margin, alpha, seed_var, n_ref) - target,
                        20, 1e6))


def seed_variance(cfg, row) -> float:
    """The seed variance of Δ at the primary endpoint on the patients of `power_r.tsv` (0 without the seed term)."""
    if not cfg["analysis"]["seed_variance_in_interval"]:
        return 0.0
    return float(row["a0_sd_seed"]) ** 2 * (1 / int(row["a0_seeds"]) + 1 / int(row["a1_seeds"]))


def _scores(rng, y: np.ndarray, n_classes: int, mu: float, rho: float):
    """Scores of two models. Class k has mean mu in its own column; the noise of model 1 has the
    correlation rho with the noise of model 0."""
    mean = mu * np.eye(n_classes)[y]
    e0, e1 = rng.normal(size=mean.shape), rng.normal(size=mean.shape)
    return mean + e0, mean + rho * e0 + np.sqrt(1 - rho ** 2) * e1


def _macro(scores: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(B,) the macro AUROC of each weight row."""
    return np.mean([weighted_auroc(y == c, scores[:, c], w) for c in range(scores.shape[1])], axis=0)


def noise_correlation(r: float, mu: float, y: np.ndarray, n_classes: int, key: str, replicates: int = 300) -> float:
    """The correlation rho of the noise for which the macro AUROC estimates of the two models have
    the correlation r (the same datasets at every rho, so the search is smooth)."""
    ones = np.ones((1, len(y)))

    def realized(rho: float) -> float:
        rng = seed_rule.rng("power_calibration", bag=key)
        pairs = np.array([[_macro(s, y, ones)[0] for s in _scores(rng, y, n_classes, mu, rho)]
                          for _ in range(replicates)])
        return float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])

    if realized(0.999) <= r:
        return 0.999
    return float(brentq(lambda rho: realized(rho) - r, 0.0, 0.999, xtol=1e-3))


def simulate_macro(auc: float, counts, r: float, margin: float, alpha: float, sims: int = 400, resamples: int = 500,
                   key: str = "", seed_var: float = 0.0) -> dict:
    """Power of the paired bootstrap test for the macro AUROC. `counts`: the patients of each class.
    A dataset is non-inferior if the `alpha` quantile of the bootstrap difference is above -margin.
    `seed_var`: the seed variance of the difference in this cohort; each dataset gets one seed shift
    of the difference and each resample one more seed draw, as the interval of `aim1.analysis.delta`."""
    counts = np.asarray(counts, dtype=int)
    if counts.min() < 1:
        raise ValueError(f"the macro AUROC needs patients in every class; the counts are {counts.tolist()}")
    n_classes, n = len(counts), int(counts.sum())
    y = np.repeat(np.arange(n_classes), counts)
    mu = float(np.sqrt(2) * norm.ppf(auc))      # the binormal AUROC of one class against the rest is Phi(mu / sqrt(2))
    key = f"{key}:{auc:.4f}:{r:.4f}"
    rho = noise_correlation(r, mu, y, n_classes, key)
    rng = seed_rule.rng("power_simulation", bag=key)
    wins, se_delta = 0, []
    for _ in range(sims):
        s0, s1 = _scores(rng, y, n_classes, mu, rho)
        w = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
        delta = _macro(s1, y, w) - _macro(s0, y, w)
        if seed_var > 0:
            delta = delta + np.sqrt(seed_var) * (rng.standard_normal() + rng.standard_normal(resamples))
        wins += bool(np.nanquantile(delta, alpha) > -margin)
        se_delta.append(np.nanstd(delta, ddof=1))
    p = wins / sims
    return {"power": p, "power_mc_se": float(np.sqrt(p * (1 - p) / sims)), "rho": rho, "se_delta": float(np.mean(se_delta))}


def power_from_se(se_delta: float, margin: float, alpha: float) -> float:
    """Power of the one-sided test for a known standard error of the difference (true difference zero)."""
    return float(norm.cdf(margin / se_delta - norm.ppf(1 - alpha)))


def labelled_counts(cfg, cohort: str, task: str) -> np.ndarray | None:
    """The patients of a cohort in each class of the task (the unlabelled are left out), or None if
    the cohort has no labels for the task."""
    spec = cfg["training"]["label_tables"].get(cohort) or {"file": f"{cohort}_labels.parquet"}
    table = pd.read_parquet(cfg.output("labels") / spec["file"])
    if task not in table.columns:
        return None
    classes = cfg["training"]["tasks"][task]["classes"]
    index = [class_index(v, classes) for v in table[task]]
    return np.bincount([i for i in index if i is not None], minlength=len(classes))


def pair_row(cfg, task: str, cohort: str, auc: float, r: float, counts: np.ndarray, sims: int, resamples: int,
             se_delta_ref: float, n_ref: int, seed_var_ref: float = 0.0) -> dict:
    """One row. `se_delta_ref` is the bootstrap SE of the difference that `power_r.tsv` has for `n_ref` patients,
    and `seed_var_ref` the seed variance of the difference on them (`seed_variance`)."""
    a = cfg["analysis"]
    margin, alpha = float(cfg["design_choices"]["ni_margin"]), (1 - float(a["ci_level"])) / 2
    classes = cfg["training"]["tasks"][task]["classes"]
    n = int(counts.sum())
    seed_var = seed_var_ref * n_ref / n
    row = {"task": task, "cohort": cohort, "classes": len(classes), "n_patients": n,
           "class_counts": ";".join(str(c) for c in counts), "smaller_class_share": float(counts.min() / n),
           "auroc": auc, "r": r, "margin": margin, "n_needed": float("nan"), "seed_se": float(np.sqrt(seed_var)),
           "power_measured_se": power_from_se(float(np.sqrt((se_delta_ref ** 2 + seed_var_ref) * n_ref / n)),
                                              margin, alpha)}
    if len(classes) == 2:
        prevalence = float(counts[POSITIVE] / n)
        se = float(np.sqrt(se_paired(se_auc(auc, counts[POSITIVE], counts[1 - POSITIVE]), r) ** 2 + seed_var))
        p = float(norm.cdf(margin / se - norm.ppf(1 - alpha)))
        return {**row, "method": "hanley_mcneil", "power": p, "power_mc_se": float("nan"),
                "n_needed": ceil(n_needed(0.8, auc, prevalence, r, margin, alpha, seed_var_ref, n_ref)), "se_delta": se}
    sim = simulate_macro(auc, counts, r, margin, alpha, sims, resamples, key=f"{task}:{cohort}", seed_var=seed_var)
    return {**row, "method": "simulation", "power": sim["power"], "power_mc_se": sim["power_mc_se"],
            "se_delta": sim["se_delta"]}


def power_pairs(cfg, power_r: pd.DataFrame, sims: int = 400, resamples: int = 500) -> pd.DataFrame:
    """The power of each task in `power_r` in TCGA-BRCA (pooled out-of-fold) and in each external cohort."""
    cohorts = {"tcga_brca": [t for t in power_r["task"]]}
    for cohort, tasks in cfg["analysis"]["external_tasks"].items():
        cohorts[cohort] = [t for t in tasks if t in set(power_r["task"])]
    rows = []
    for cohort, tasks in cohorts.items():
        for task in tasks:
            counts = labelled_counts(cfg, cohort, task)
            if counts is None:
                continue
            p = power_r[power_r["task"] == task].iloc[0]
            rows.append(pair_row(cfg, task, cohort, float(p["m_a0"]), float(p["r"]), counts, sims, resamples,
                                 float(p["se_delta"]), int(p["n_patients"]), seed_variance(cfg, p)))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power-r", required=True, help="power_r.tsv of aim1.analysis.power_r")
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--sims", type=int, default=400, help="datasets for the simulated power of T5")
    parser.add_argument("--resamples", type=int, default=500, help="bootstrap resamples in each simulated dataset")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.power_r)
    table = power_pairs(cfg, pd.read_csv(path, sep="\t"), args.sims, args.resamples)
    out.mkdir(parents=True)
    table.to_csv(out / "power_pairs.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "power_pairs.tsv", inputs=[path], config_path=cfg.path,
                     extra={"step": "power_pairs", "sims": args.sims, "resamples": args.resamples})
    print(table[["task", "cohort", "n_patients", "auroc", "r", "method", "power", "power_measured_se", "n_needed"]].round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
