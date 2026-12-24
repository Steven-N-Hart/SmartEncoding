"""Δ of A1 by slide-size tertile (Fig. 3d).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.tertiles --out $W/analysis/v1/tertiles

For each tissue-wide trained task (`analysis.h1a.tissue_wide` without the retrieval tasks), each encoder of e*_t with
the aggregator of `aggregator_choice.tsv`, and each fraction budget, it gives Δ of the arm of `analysis.primary` in its regime
for each tertile of N. N is the number of tiles of the bag on the grid of the encoder, which A0 reads in full
(`n_tiles` of the A0 cell). The tertiles are those of N over the labelled patients of the split. Within a tertile Δ,
its interval and verdict are those of `aim1.analysis.delta` on the patients of the tertile, with the resamples
of that subset. A tertile whose resample lacks a class is left out and listed in `missing.tsv`.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import Cell, read_cell, resample_counts, run_keys
from aim1.analysis.cells import sparse_seeds
from aim1.analysis.delta import delta
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp

TERTILES = ["small", "medium", "large"]


def subset(cell: Cell, keep: np.ndarray) -> Cell:
    """The cell of the patients with `keep` (a boolean mask over its patients)."""
    return dataclasses.replace(cell, patients=cell.patients[keep], y=cell.y[keep], scores=cell.scores[:, keep],
                               thresholds=cell.thresholds[:, keep], n_tiles=cell.n_tiles[:, keep],
                               folds=None if cell.folds is None else cell.folds[keep])


def tertile_labels(n: np.ndarray) -> np.ndarray:
    """The tertile of each N: the tertiles are of the values, so equal N share a tertile."""
    return pd.qcut(pd.Series(n), 3, labels=TERTILES).astype(str).to_numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    paths = [cfg.output("a0") / "aggregator_choice.tsv", cfg.output("a0") / "e_star.tsv"]
    choice, e_star = (pd.read_csv(p, sep="\t") for p in paths)
    a = cfg["analysis"]
    arm, regime = a["primary"]["arm"], a["primary"]["regime"]
    tasks = [t for t in a["h1a"]["tissue_wide"] if t in cfg["training"]["tasks"]]
    budgets = [seed_rule.budget(fraction=float(f)) for f in cfg["budgets"]["fractions"]]
    pred_dir = cfg.output("predictions")
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    rows, missing = [], []
    for task, encoder in sorted(set(zip(e_star["task"], e_star["encoder"]))):
        if task not in tasks:
            continue
        agg = choice[(choice["task"] == task) & (choice["encoder"] == encoder)]["aggregator"].iloc[0]
        classes = cfg["training"]["tasks"][task]["classes"]
        hps = {f: best_hp(pred_dir, cfg, task, encoder, agg, f)
               for f in range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))}
        a0 = read_cell(pred_dir, run_keys(task, encoder, agg, "A0", "all", "none", hps, a0_seeds), args.split, classes)
        n = a0.n_tiles[0]
        label = tertile_labels(n)
        for b in budgets:
            cell = (task, encoder, agg, arm, b, regime)
            try:
                sparse = read_cell(pred_dir, run_keys(task, encoder, agg, arm, b, regime, hps,
                                                      sparse_seeds(cfg, cell, e_star)), args.split, classes)
            except FileNotFoundError as e:
                missing.append({"task": task, "encoder": encoder, "arm": arm, "budget": b, "tertile": "", "error": str(e)})
                continue
            for t in TERTILES:
                keep = label == t
                a0_t, sparse_t = subset(a0, keep), subset(sparse, keep)
                try:
                    d = delta(a0_t, sparse_t, cfg, resample_counts(a0_t, int(a["bootstrap_resamples"])))
                except ValueError as e:
                    missing.append({"task": task, "encoder": encoder, "arm": arm, "budget": b, "tertile": t, "error": str(e)})
                    continue
                rows.append({"task": task, "encoder": encoder, "aggregator": agg, "arm": arm, "budget": b,
                             "regime": regime, "split": args.split, "tertile": t, "n_patients": int(keep.sum()),
                             "n_low": int(n[keep].min()), "n_high": int(n[keep].max()), **d})
    out.mkdir(parents=True)
    extra = {"step": "tertiles", "split": args.split, "rows": len(rows), "missing": len(missing), "args": vars(args)}
    for name, frame in {"tertiles.tsv": pd.DataFrame(rows), "missing.tsv": pd.DataFrame(missing)}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=paths, config_path=cfg.path, extra=extra)
    print(f"{len(rows)} rows; {len(missing)} missing; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
