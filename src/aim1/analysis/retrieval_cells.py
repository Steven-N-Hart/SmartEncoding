"""Retrieval for every arm and budget (the R1 and R2 panels of Fig. 3b and
Supplementary Fig. 7e). It uses the functions of `aim1.analysis.retrieval_delta` and of
`aim1.train.a6_oracle`.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.retrieval_cells --out $W/analysis/v1/retrieval_cells

The cells are those of the run matrix (`aim1.analysis.cells`): A1 at every budget for every
encoder of the label task (`analysis.retrieval`: T1 for R1, T5 for R2; `$W/a0/v1/aggregator_choice.tsv`),
and A2 to A7 at every budget at e*_t of the retrieval task (`e_star.tsv`). Each cell is retrieved as the
primary cell of `retrieval_delta`: the query bags are the labelled bags of the outer test fold, and the
database is the labelled bags of the other folds. A bag is the mean embedding of the tiles of a stored
test draw, for the query and the database bags alike, with one retrieval for each draw. A0, the
mean of all tiles, is retrieved once for each task and encoder.

A6 has no stored bags (`aim1.train.a6_oracle`). In outer fold f, every bag takes the b tiles with the
highest attention of the A0 gated ABMIL model of seed 0 for the label task, the encoder and fold f, at
the configuration that the A0 search selected for ABMIL in that fold. Ties are in the order of the key
of the bag index store (test_bag|cohort|bag|grid|A6|budget|0). The queries of fold f are its test bags,
so that model did not train on them. A6 has one draw, as A5 and A7 have.

Δ, its interval and verdict, and the flip rate come from `retrieval_delta.retrieval_delta`: the
macro-F1 for each draw, averaged over the draws, and the paired bootstrap over the query patients with
the resamples of T1 and T5. There is no seed term. `median_tiles` is the median tile count of the
sparse query bags (for b*, `aim1.analysis.bstar`). Retrieval has no training regime, so `regime` is
`none`. A cell without its stored bags or attention is left out and listed in `missing.tsv`. The raw
result of every query, cell and draw is in `<task>__<encoder>__<split>.parquet`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.retrieval import bag_means
from aim1.analysis.retrieval_delta import query_rows, retrieval_delta, sparse_means
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.a6_oracle import a6_tiles, attention_run, bag_score, read_attention
from aim1.train.datasets import TaskBag, grid_of, load_task, n_folds, stored_draws
from aim1.train.registry import RunSpec


def matrix_cells(cfg, choice: pd.DataFrame, e_star: pd.DataFrame, tasks, encoders, arms, budgets) -> list[tuple]:
    """(task, encoder, arm, budget) of each cell: A1 for every encoder of the label task, the other arms at e*_t."""
    star = e_star.set_index("task")["encoder"]
    cells = []
    for name in tasks:
        label = cfg["analysis"]["retrieval"][name]["labels"]
        for encoder in sorted(choice.loc[choice["task"] == label, "encoder"].unique()):
            if encoders and encoder not in encoders:
                continue
            for arm in arms:
                if arm == "A1" or encoder == star[name]:
                    cells += [(name, encoder, arm, b) for b in budgets]
    return cells


def stored_tiles(cfg, label: str, bags: list[TaskBag], grid: str, arm: str, budget: str) -> dict:
    """The stored test draws of the bags for one arm and budget."""
    stored = {}
    for cohort in cfg["training"]["tasks"][label]["cohorts"]:
        path = cfg.output("bags") / cohort / grid / arm / f"{budget}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        stored.update(stored_draws(path, [b for b in bags if b.cohort == cohort]))
    return stored


def a6_fold_tiles(cfg, label: str, encoder: str, bags: list[TaskBag], budget: str, fold: int,
                  runs_dir: Path, pred_dir: Path) -> dict:
    """Draw 0 of A6 for every bag in outer fold `fold`: the top b tiles of the A0 attention of that fold."""
    # attention_run reads the task, the encoder and the fold of the spec.
    spec = RunSpec(label, encoder, cfg["training"]["attention"]["aggregator"], "A6", budget, "primary", fold, 0, "h0")
    attention = read_attention(runs_dir, attention_run(cfg, spec, pred_dir).key, sorted({b.cohort for b in bags}))
    grid = grid_of(cfg, encoder)
    out = {}
    for b in bags:
        s = seed_rule.seed("test_bag", cohort=b.cohort, bag=b.name, grid=grid, arm="A6", budget=budget, draw=0)
        out[(b.name, 0)] = a6_tiles(b, budget, cfg["budgets"], bag_score(b, attention), s)
    return out


def draw_rows(bags: list[TaskBag], features: dict, stored: dict, draw: int, folds: int) -> pd.DataFrame:
    """The queries of one draw, with the tile count of each query bag."""
    rows = query_rows(bags, sparse_means(features, bags, stored, draw), folds)
    n = {name: len(idx) for (name, d), idx in stored.items() if d == draw}
    return rows.assign(draw=draw, n_tiles=rows["patient_id"].map(n))


def a0_raw(bags: list[TaskBag], features: dict, folds: int) -> pd.DataFrame:
    rows = query_rows(bags, bag_means(features, bags), folds)
    n = {b.name: b.n for b in bags}
    return rows.assign(arm="A0", budget="all", draw=0, n_tiles=rows["patient_id"].map(n))


def cell_raw(cfg, label: str, encoder: str, arm: str, budget: str, bags: list[TaskBag], features: dict,
             folds: int, runs_dir: Path, pred_dir: Path) -> pd.DataFrame:
    """The raw queries of one sparse cell: one retrieval for each stored draw, or for A6 one for each fold."""
    if arm == "A6":
        frames = []
        for fold in range(folds):
            rows = draw_rows(bags, features, a6_fold_tiles(cfg, label, encoder, bags, budget, fold, runs_dir,
                                                           pred_dir), 0, folds)
            frames.append(rows[rows["outer_fold"] == fold])
        raw = pd.concat(frames).sort_values("patient_id", ignore_index=True)
    else:
        stored = stored_tiles(cfg, label, bags, grid_of(cfg, encoder), arm, budget)
        raw = pd.concat([draw_rows(bags, features, stored, d, folds) for d in sorted({d for _, d in stored})],
                        ignore_index=True)
    return raw.assign(arm=arm, budget=budget)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test", choices=["outer_test"])
    parser.add_argument("--tasks", nargs="+", help="default: every retrieval task (analysis.retrieval)")
    parser.add_argument("--encoders", nargs="+", help="default: every encoder of the label task")
    parser.add_argument("--arms", nargs="+", default=["A1", "A2", "A3", "A4", "A5", "A6", "A7"])
    parser.add_argument("--budgets", nargs="+", help="default: every budget (budgets)")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    paths = [cfg.output("a0") / "aggregator_choice.tsv", cfg.output("a0") / "e_star.tsv"]
    choice, e_star = (pd.read_csv(p, sep="\t") for p in paths)
    b = cfg["budgets"]
    budgets = args.budgets or ([seed_rule.budget(fraction=float(f)) for f in b["fractions"]]
                               + [seed_rule.budget(count=int(c)) for c in b["counts"]])
    tasks = args.tasks or list(cfg["analysis"]["retrieval"])
    cells = matrix_cells(cfg, choice, e_star, tasks, args.encoders, args.arms, budgets)
    runs_dir, pred_dir = cfg.output("runs"), cfg.output("predictions")
    out.mkdir(parents=True)
    rows, missing, inputs = [], [], list(paths)
    for name, encoder in dict.fromkeys((c[0], c[1]) for c in cells):
        label = cfg["analysis"]["retrieval"][name]["labels"]
        task = cfg["training"]["tasks"][label]
        bags, features = load_task(cfg, label, encoder)
        folds = n_folds(cfg, task["cohorts"])
        a0 = a0_raw(bags, features, folds)
        frames = [a0]
        for _, _, arm, budget in (c for c in cells if c[:2] == (name, encoder)):
            try:
                raw = cell_raw(cfg, label, encoder, arm, budget, bags, features, folds, runs_dir, pred_dir)
            except FileNotFoundError as e:
                missing.append({"task": name, "encoder": encoder, "arm": arm, "budget": budget, "error": str(e)})
                continue
            frames.append(raw)
            rows.append({"task": name, "encoder": encoder, "aggregator": "none", "arm": arm, "budget": budget,
                         "regime": "none", "split": args.split,
                         **retrieval_delta(pd.concat([a0, raw], ignore_index=True), len(task["classes"]),
                                           task["cohorts"], args.split, cfg),
                         "median_tiles": float(np.median(raw["n_tiles"]))})
            print(f"{name} {encoder} {arm} {budget}: delta {rows[-1]['delta']:.4f} "
                  f"[{rows[-1]['delta_low']:.4f}, {rows[-1]['delta_high']:.4f}]", flush=True)
        raw_path = out / f"{name}__{encoder}__{args.split}.parquet"
        pd.concat(frames, ignore_index=True).assign(task=name, encoder=encoder, grid=grid_of(cfg, encoder),
                                                    split=args.split).to_parquet(raw_path, index=False)
        write_provenance(raw_path, inputs=paths, config_path=cfg.path, extra={"step": "retrieval_cells", "split": args.split})
        inputs.append(raw_path)
    extra = {"step": "retrieval_cells", "split": args.split, "cells": len(cells), "complete": len(rows), "args": vars(args)}
    for file, frame in {"retrieval_cells.tsv": pd.DataFrame(rows), "missing.tsv": pd.DataFrame(missing)}.items():
        frame.to_csv(out / file, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / file, inputs=inputs, config_path=cfg.path, extra=extra)
    print(f"{len(rows)} of {len(cells)} cells complete; {len(missing)} miss an input; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
