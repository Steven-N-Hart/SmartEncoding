"""The correlation r between the A0 and A1 estimates, and the seed check.

Run from the root of the repository, after `source configs/env.sh`, when the inner-validation predictions of A0 and A1 exist:

    uv run python -m aim1.analysis.power_r --out $W/analysis/v1/power_r

For each trained task, at e*_t with its chosen aggregator (`$W/a0/v1/e_star.tsv`), it reads the
inner-validation predictions of A0 and of A1 at 10 % in the primary regime. A bootstrap resample
draws patients with replacement and keeps all seeds and draws of a patient. The same resamples
score A0 and A1 (`aim1.analysis.bootstrap`), so r is the Pearson correlation of the two metrics
over the resamples. The formula of the power calculation (Hanley and McNeil, 1983) uses r through
SE(A1 - A0) = SE * sqrt(2 (1 - r)); `se_delta_from_r` checks this against the bootstrap SE of
the difference.

The seed check compares the A0 seed-to-seed SD divided by sqrt(`seed_check.seeds`)
with the bootstrap SE of the difference: if it is more than `seed_check.max_ratio` of the SE,
`add_seeds` is true for the task. The patient bootstrap keeps the training seeds fixed, so its
interval does not include the seed variation.

The code reads only `inner_val` rows (`aim1.analysis.select_a0.read_inner_val_cell`). The
retrieval tasks have no model fits and are not in the table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import Cell, cell_metric, check_paired, resample_counts, run_keys, unit_metrics
from aim1.analysis.select_a0 import INNER, read_inner_val_cell
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp


def paired_bootstrap(a0: Cell, a1: Cell, resamples: int) -> dict:
    """r and the standard errors of the metric of A0, of A1 and of their difference."""
    check_paired(a0, a1)
    counts = resample_counts(a0, resamples)
    m0, m1 = cell_metric(a0, counts), cell_metric(a1, counts)
    se0, se1, se_delta = m0.std(ddof=1), m1.std(ddof=1), (m1 - m0).std(ddof=1)
    return {"r": float(np.corrcoef(m0, m1)[0, 1]), "se_a0": float(se0), "se_a1": float(se1),
            "se_delta": float(se_delta), "resamples": resamples}


def se_delta_from_r(se0: float, se1: float, r: float) -> float:
    """SE of a difference of two correlated estimates."""
    return float(np.sqrt(se0 ** 2 + se1 ** 2 - 2 * r * se0 * se1))


def seed_check(a0_sd: float, se_delta: float, seeds: int, max_ratio: float) -> dict:
    scaled = a0_sd / np.sqrt(seeds)
    return {"a0_sd_seed": a0_sd, "sd_over_sqrt_seeds": float(scaled), "ratio": float(scaled / se_delta),
            "add_seeds": bool(scaled > max_ratio * se_delta)}


def power_cell(cfg, pred_dir, task: str, encoder: str, aggregator: str, folds, a0_seeds, a1_seeds, hp=None) -> dict:
    """r, the SEs and the seed check of one task. `hp` forces one configuration for every fold
    (only for tests on data of the slice); the default is the one that the A0 search selected."""
    a = cfg["analysis"]
    hps = {int(f): hp or best_hp(Path(pred_dir), cfg, task, encoder, aggregator, int(f)) for f in folds}
    classes = cfg["training"]["tasks"][task]["classes"]
    a0 = read_inner_val_cell(pred_dir, run_keys(task, encoder, aggregator, "A0", "all", "none", hps, a0_seeds), classes)
    budget = seed_rule.budget(fraction=float(a["primary"]["fraction"]))
    a1 = read_inner_val_cell(pred_dir, run_keys(task, encoder, aggregator, "A1", budget, a["primary"]["regime"], hps,
                                                a1_seeds), classes)
    ones = np.ones(len(a0.patients))
    per_seed = unit_metrics(a0, ones)[0]
    boot = paired_bootstrap(a0, a1, int(a["bootstrap_resamples"]))
    counts = np.bincount(a0.y, minlength=len(classes))
    return {"task": task, "encoder": encoder, "aggregator": aggregator, "n_patients": len(a0.patients),
            "class_counts": ";".join(str(c) for c in counts), "smaller_class_share": float(counts.min() / counts.sum()),
            "m_a0": float(cell_metric(a0, ones)[0]), "m_a1": float(cell_metric(a1, ones)[0]),
            "a0_seeds": len(a0.seeds), "a1_seeds": len(a1.seeds), **boot,
            "se_delta_from_r": se_delta_from_r(boot["se_a0"], boot["se_a1"], boot["r"]),
            **seed_check(float(per_seed.std(ddof=1)) if len(per_seed) > 1 else float("nan"), boot["se_delta"],
                         int(a["seed_check"]["seeds"]), float(a["seed_check"]["max_ratio"]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    parser.add_argument("--cells", nargs="+", help="task:encoder:aggregator, instead of the e*_t table (tests)")
    parser.add_argument("--folds", nargs="+", default=["all"])
    parser.add_argument("--a0-seeds", nargs="+", type=int, help="default: seeds.training_seeds.a0")
    parser.add_argument("--a1-seeds", nargs="+", type=int, help="default: seeds.training_seeds.tier1")
    parser.add_argument("--hp", help="one configuration for every fold; only for tests on the slice")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    pred_dir = cfg.output("predictions")
    inputs = []
    if args.cells:
        cells = [tuple(c.split(":")) for c in args.cells]
    else:
        path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
        table = pd.read_csv(path, sep="\t")
        cells = [(r.task, r.encoder, r.aggregator) for r in table.itertuples() if r.aggregator != "none"]
        inputs.append(path)
    a0_seeds = args.a0_seeds or list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a1_seeds = args.a1_seeds or list(range(int(cfg["seeds"]["training_seeds"]["tier1"])))
    rows = []
    for task, encoder, aggregator in cells:
        folds = (range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"])) if args.folds == ["all"]
                 else [int(f) for f in args.folds])
        rows.append(power_cell(cfg, pred_dir, task, encoder, aggregator, folds, a0_seeds, a1_seeds, args.hp))
    out.mkdir(parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "power_r.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "power_r.tsv", inputs=inputs, config_path=cfg.path,
                     extra={"step": "power_r", "split": INNER, "a0_seeds": a0_seeds, "a1_seeds": a1_seeds})
    print(table[["task", "encoder", "aggregator", "n_patients", "m_a0", "m_a1", "r", "se_delta", "ratio",
                 "add_seeds"]].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
