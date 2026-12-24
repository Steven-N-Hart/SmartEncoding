"""Δ in each outer fold of TCGA-BRCA (Supplementary Fig. 2a).

Run from the root of the repository, after `source configs/env.sh`, after `aim1.analysis.primary`:

    uv run python -m aim1.analysis.fold_delta --primary $W/analysis/v1/primary/primary_table.tsv \\
        --out $W/analysis/v1/fold_delta

For each TCGA-BRCA task of the e*_t table, it reads the A0 and primary A1 cells exactly as
`aim1.analysis.primary` does (same encoder, aggregator, fold configurations, seeds and split). For each outer
fold f it calculates the metric of each unit on the patients of fold f, then Δ_f = M(A1) - M(A0). The interval is
the percentile interval of the paired patient bootstrap of `aim1.analysis.bootstrap` (the same resamples as the
primary table, with the patients outside fold f given weight 0), and each resample of Δ_f adds the seed term of
`aim1.analysis.delta` (the seed variance of the two cells in fold f). A resample with no patient of a class in
the fold has no metric; `n_undefined` counts these and the interval leaves them out.

`fold_delta.tsv` has one row for each task and fold. The mean of Δ_f over the folds is `delta_pf` of the primary
table; with `--primary` the script stops if the two differ.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bootstrap import Cell, check_paired, interval, resample_counts, unit_metrics
from aim1.analysis.delta import seed_variance, with_seed_term
from aim1.analysis.primary import primary_cells
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds


def fold_deltas(a0: Cell, sparse: Cell, cfg, counts: np.ndarray | None = None) -> list[dict]:
    """Δ of one sparse cell against its A0 cell in each outer fold, with the bootstrap interval and verdict."""
    check_paired(a0, sparse)
    if a0.folds is None:
        raise ValueError("the cell has no outer folds")
    a = cfg["analysis"]
    margin = float(cfg["design_choices"]["ni_margin"])
    counts = resample_counts(a0, int(a["bootstrap_resamples"])) if counts is None else counts
    rows = []
    for f in np.unique(a0.folds):
        mask = (a0.folds == f).astype(float)
        m0, m1 = unit_metrics(a0, mask)[0], unit_metrics(sparse, mask)[0]
        patient_boot = unit_metrics(sparse, counts * mask).mean(axis=1) - unit_metrics(a0, counts * mask).mean(axis=1)
        boot = with_seed_term(patient_boot, seed_variance(sparse, m1) + seed_variance(a0, m0), a0, cfg)
        ok = np.isfinite(boot)
        if not ok.any():
            raise ValueError(f"fold {int(f)} has no resample with both classes")
        low, high = interval(boot[ok], float(a["ci_level"]))
        rows.append({"fold": int(f), "n_patients": int(mask.sum()), "m_a0": float(m0.mean()),
                     "m_sparse": float(m1.mean()), "delta": float(m1.mean() - m0.mean()), "delta_low": low,
                     "delta_high": high, "ni": bool(low > -margin), "n_undefined": int((~ok).sum()),
                     "resamples": len(counts), "margin": margin})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--primary", help="primary_table.tsv; the mean of Δ_f is checked against its delta_pf")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--tasks", nargs="+", help="default: every TCGA-BRCA task of the e*_t table")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    e_star = pd.read_csv(path, sep="\t")
    e_star = e_star[e_star["aggregator"] != "none"]
    if args.tasks:
        e_star = e_star[e_star["task"].isin(args.tasks)]
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a1_seeds = list(range(int(cfg["seeds"]["training_seeds"]["tier1"])))
    primary = pd.read_csv(args.primary, sep="\t").set_index("task") if args.primary else None
    rows = []
    for r in e_star.itertuples():
        folds = range(n_folds(cfg, cfg["training"]["tasks"][r.task]["cohorts"]))
        a0, a1 = primary_cells(cfg, cfg.output("predictions"), r.task, r.encoder, r.aggregator, folds, a0_seeds,
                               a1_seeds, args.split)
        if a0.cohorts != ("tcga_brca",) or a0.folds is None:
            continue
        counts = resample_counts(a0, int(cfg["analysis"]["bootstrap_resamples"]))
        task_rows = fold_deltas(a0, a1, cfg, counts)
        if primary is not None:
            mean = float(np.mean([x["delta"] for x in task_rows]))
            want = float(primary.loc[r.task, "delta_pf"])
            if abs(mean - want) > 1e-7:   # the table has 6 significant digits
                raise ValueError(f"{r.task}: the mean of Δ over the folds is {mean:.6f}, delta_pf is {want:.6f}")
        rows += [{"task": r.task, "encoder": r.encoder, "aggregator": r.aggregator, "split": args.split, **x}
                 for x in task_rows]
    table = pd.DataFrame(rows)
    out.mkdir(parents=True)
    table.to_csv(out / "fold_delta.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "fold_delta.tsv", inputs=[path] + ([Path(args.primary)] if args.primary else []),
                     config_path=cfg.path, extra={"step": "fold_delta", "split": args.split, "a0_seeds": a0_seeds,
                                                  "a1_seeds": a1_seeds})
    print(table[["task", "fold", "n_patients", "m_a0", "delta", "delta_low", "delta_high", "ni",
                 "n_undefined"]].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
