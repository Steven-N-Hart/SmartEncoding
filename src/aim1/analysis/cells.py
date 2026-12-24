"""Δ and the flip rate of every cell of the run matrix (Fig. 3, Supplementary Figs. 3 and 4,
Supplementary Tables 5, 6 and 8). The table is the input of b* (`aim1.analysis.bstar`) and of the
flip analyses (`aim1.analysis.flip_summary`).

Run from the root of the repository, after `source configs/env.sh`, on the outer-test predictions:

    uv run python -m aim1.analysis.cells --out $W/analysis/v1/cells

A cell is a task, an encoder with the aggregator that the exhaustive pipeline uses
for it (`$W/a0/v1/aggregator_choice.tsv`), an arm, a budget and a regime. The arm A1 has a cell
for every encoder; the other arms only at e*_t (`e_star.tsv`). The A0 cell is A0
of the same task, encoder and aggregator, with the seeds of `seeds.training_seeds.a0`. The sparse
cell has the seeds of `seeds.training_seeds.other_sparse`; the primary cell (the primary arm and
budget at e*_t, `analysis.primary`) has those of `tier1`. Both use the configuration that the A0
search selected for each fold. Each row has Δ with its interval and verdict (`aim1.analysis.delta`)
and the flip rate (`aim1.analysis.flip`), on the same resamples. A cell with a missing run is left
out and listed in `missing.tsv`, so that a partial store gives a partial table and not an error.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import read_cell, resample_counts, run_keys
from aim1.analysis.delta import delta
from aim1.analysis.flip import flip_rate
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp


def matrix_cells(cfg, choice: pd.DataFrame, e_star: pd.DataFrame, arms, budgets, regimes) -> list[tuple]:
    """(task, encoder, aggregator, arm, budget, regime) of each cell: A1 for every encoder, the other arms at e*_t."""
    star = set(zip(e_star["task"], e_star["encoder"]))
    cells = []
    for r in choice.itertuples(index=False):
        if r.task not in cfg["training"]["tasks"] or r.aggregator == "none":
            continue
        for arm in arms:
            if arm != "A1" and (r.task, r.encoder) not in star:
                continue
            cells += [(r.task, r.encoder, r.aggregator, arm, b, g) for b in budgets for g in regimes]
    return cells


def sparse_seeds(cfg, cell: tuple, e_star: pd.DataFrame) -> list[int]:
    """The seeds of a sparse cell: those of `tier1` for the primary cell at e*_t, otherwise other_sparse."""
    task, encoder, _, arm, budget, regime = cell
    p, s = cfg["analysis"]["primary"], cfg["seeds"]["training_seeds"]
    star = (task, encoder) in set(zip(e_star["task"], e_star["encoder"]))
    tier1 = star and (arm, budget, regime) == (p["arm"], seed_rule.budget(fraction=float(p["fraction"])), p["regime"])
    return list(range(int(s["tier1"] if tier1 else s["other_sparse"])))


def cell_rows(cfg, pred_dir, cells: list[tuple], e_star: pd.DataFrame, split: str) -> tuple[list[dict], list[dict]]:
    """The rows of the cells whose runs are complete, and the cells that miss a run."""
    rows, missing, hps, a0_cells = [], [], {}, {}
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    resamples = int(cfg["analysis"]["bootstrap_resamples"])
    for cell in cells:
        task, encoder, agg, arm, budget, regime = cell
        classes = cfg["training"]["tasks"][task]["classes"]
        try:
            if (task, encoder, agg) not in hps:
                folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
                hps[(task, encoder, agg)] = {f: best_hp(Path(pred_dir), cfg, task, encoder, agg, f) for f in folds}
                a0_cells[(task, encoder, agg)] = read_cell(
                    pred_dir, run_keys(task, encoder, agg, "A0", "all", "none", hps[(task, encoder, agg)], a0_seeds),
                    split, classes)
            a0 = a0_cells[(task, encoder, agg)]
            seeds = sparse_seeds(cfg, cell, e_star)
            sparse = read_cell(pred_dir, run_keys(task, encoder, agg, arm, budget, regime, hps[(task, encoder, agg)],
                                                  seeds), split, classes)
        except FileNotFoundError as e:
            missing.append({"task": task, "encoder": encoder, "aggregator": agg, "arm": arm, "budget": budget,
                            "regime": regime, "error": str(e)})
            continue
        counts = resample_counts(a0, resamples)
        rows.append({"task": task, "encoder": encoder, "aggregator": agg, "arm": arm, "budget": budget,
                     "regime": regime, "split": split, "n_patients": len(a0.patients),
                     **delta(a0, sparse, cfg, counts), **flip_rate(a0, sparse, cfg, "a0", counts)})
    return rows, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--arms", nargs="+", default=["A1", "A2", "A3", "A4", "A5", "A6", "A7"])
    parser.add_argument("--budgets", nargs="+", help="default: every budget (budgets)")
    parser.add_argument("--regimes", nargs="+", default=["primary"], choices=["primary", "secondary"])
    parser.add_argument("--tasks", nargs="+", help="default: every trained task")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    paths = [cfg.output("a0") / "aggregator_choice.tsv", cfg.output("a0") / "e_star.tsv"]
    choice, e_star = (pd.read_csv(p, sep="\t") for p in paths)
    if args.tasks:
        choice = choice[choice["task"].isin(args.tasks)]
    b = cfg["budgets"]
    budgets = args.budgets or ([seed_rule.budget(fraction=float(f)) for f in b["fractions"]]
                               + [seed_rule.budget(count=int(c)) for c in b["counts"]])
    cells = matrix_cells(cfg, choice, e_star, args.arms, budgets, args.regimes)
    rows, missing = cell_rows(cfg, cfg.output("predictions"), cells, e_star, args.split)
    out.mkdir(parents=True)
    extra = {"step": "cells", "split": args.split, "cells": len(cells), "complete": len(rows), "args": vars(args)}
    for name, frame in {"cells.tsv": pd.DataFrame(rows), "missing.tsv": pd.DataFrame(missing)}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=paths, config_path=cfg.path, extra=extra)
    print(f"{len(rows)} of {len(cells)} cells complete; {len(missing)} miss a run; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
