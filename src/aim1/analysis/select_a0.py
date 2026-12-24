"""The aggregator choice, e*_t, the seed SD and the encoder list of the external cohorts.

Run from the root of the repository, after `source configs/env.sh`, when the A0 runs are
complete (all seeds, with the configuration that the search selected for each fold):

    uv run python -m aim1.analysis.select_a0 --out $W/a0/v1

It reads the prediction store and the retrieval summary of `aim1.analysis.retrieval`, and writes five
tables:

- `a0_cells.tsv`: for each task, encoder and aggregator, the inner-validation metric of each
  seed, its mean and its seed-to-seed SD (ddof = 1), and the configuration of each fold.
- `aggregator_choice.tsv`: for each task and encoder, the aggregator with the best mean
  metric over the seeds (ties: the first of `training.aggregators`).
- `e_star.tsv`: for each task, e*_t, the encoder with the best score of its chosen
  aggregator (ties: the first encoder of `cache_audit.embedding_dim`). The candidates are the
  encoders with a packed cache for the task, so F1 and F2 have five. R1 and R2 take the macro-F1 of
  the retrieval summary.
- `seed_sd.tsv`: the seed-to-seed SD of A0 at e*_t, for each trained task. Retrieval has
  no training seeds.
- `batch4b_encoders.tsv`: for each external cohort, the encoders to embed it with: the e*_t of each
  task that the cohort scores (`analysis.external_tasks`), and the encoders that run on every external
  cohort (`external_encoders`). The `batch` column is `4a` for the latter on BCNB and CPTAC-BRCA,
  and `4b` for every other row.

The metric of a seed is the task metric on the pooled inner-validation predictions of all outer
folds, and each patient is in the inner-validation group of one outer fold. The code
reads only rows with `split = inner_val`: the prediction files also hold
`outer_test` rows, and `read_inner_val_cell` does not load them. `assert_inner_val` stops the
scoring if a frame has any other row.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bootstrap import Cell, run_keys, to_cell, unit_metrics
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp, has_cache

INNER = "inner_val"


def assert_inner_val(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop if a frame has no rows, or any row of another split (an `outer_test` row)."""
    other = sorted(set(frame["split"]) - {INNER})
    if other or frame.empty:
        raise ValueError(f"the selection reads only {INNER} rows; got {other or 'no rows'}")
    return frame


def read_inner_val_cell(pred_dir, keys, classes) -> Cell:
    """The pooled inner-validation predictions of the runs `keys`. The files also hold
    `outer_test` rows; the filter does not load them."""
    frames = []
    for k in keys:
        path = Path(pred_dir) / f"{k}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"no predictions for the run {k}")
        frames.append(pd.read_parquet(path, filters=[("split", "==", INNER)]))
    return to_cell(assert_inner_val(pd.concat(frames, ignore_index=True)), classes)


def a0_cell(cfg, pred_dir, task: str, encoder: str, aggregator: str, folds, seeds) -> dict:
    """The metric of each seed, and the configuration of each fold, of one A0 cell."""
    hps = {int(f): best_hp(Path(pred_dir), cfg, task, encoder, aggregator, int(f)) for f in folds}
    classes = cfg["training"]["tasks"][task]["classes"]
    cell = read_inner_val_cell(pred_dir, run_keys(task, encoder, aggregator, "A0", "all", "none", hps, seeds),
                               classes)
    if cell.seeds != sorted(seeds) or len(cell.units) != len(seeds):
        raise ValueError(f"{task} {encoder} {aggregator}: the seeds are {cell.seeds}, not {sorted(seeds)}")
    per_seed = unit_metrics(cell, np.ones(len(cell.patients)))[0]
    return {"task": task, "encoder": encoder, "aggregator": aggregator, "n_seeds": len(seeds),
            "n_patients": len(cell.patients), "metric_mean": float(per_seed.mean()),
            "metric_sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else float("nan"),
            "metric_by_seed": ";".join(f"{m:.6f}" for m in per_seed),
            "hp_by_fold": ";".join(f"{f}:{hps[f]}" for f in sorted(hps))}


def choose(cells: pd.DataFrame, aggregators, encoders) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The aggregator choice, e*_t and the seed SD of the trained tasks, from the cells."""
    rank = {a: i for i, a in enumerate(aggregators)}
    erank = {e: i for i, e in enumerate(encoders)}
    chosen = []
    for (task, encoder), g in cells.groupby(["task", "encoder"], sort=False):
        best = max((r for _, r in g.iterrows()), key=lambda r: (r["metric_mean"], -rank[r["aggregator"]]))
        row = {"task": task, "encoder": encoder, "aggregator": best["aggregator"], "metric_mean": best["metric_mean"]}
        for a in aggregators:
            sel = g[g["aggregator"] == a]
            row[f"metric_mean_{a}"] = float(sel["metric_mean"].iloc[0]) if len(sel) else float("nan")
        chosen.append(row)
    choice = pd.DataFrame(chosen)
    stars, sds = [], []
    for task, g in choice.groupby("task", sort=False):
        g = g.assign(_r=g["encoder"].map(erank)).sort_values(["metric_mean", "_r"], ascending=[False, True])
        top = g.iloc[0]
        stars.append({"task": task, "metric": "auroc", "encoder": top["encoder"], "aggregator": top["aggregator"],
                      "score": top["metric_mean"], "runner_up": g.iloc[1]["encoder"] if len(g) > 1 else None,
                      "margin": top["metric_mean"] - g.iloc[1]["metric_mean"] if len(g) > 1 else float("nan"),
                      "n_candidates": len(g)})
        cell = cells[(cells["task"] == task) & (cells["encoder"] == top["encoder"])
                     & (cells["aggregator"] == top["aggregator"])].iloc[0]
        sds.append({"task": task, "encoder": top["encoder"], "aggregator": top["aggregator"],
                    "n_seeds": cell["n_seeds"], "metric_mean": cell["metric_mean"], "seed_sd": cell["metric_sd"]})
    return choice, pd.DataFrame(stars), pd.DataFrame(sds)


def add_retrieval(e_star: pd.DataFrame, seed_sd: pd.DataFrame, summary: pd.DataFrame, encoders):
    """R1 and R2 take e*_t from the pooled inner-validation macro-F1 of the retrieval summary."""
    erank = {e: i for i, e in enumerate(encoders)}
    stars, sds = [e_star], [seed_sd]
    pooled = summary[summary["split"] == INNER]
    for task, g in pooled.groupby("task", sort=True):
        g = g.assign(_r=g["encoder"].map(erank)).sort_values(["macro_f1", "_r"], ascending=[False, True])
        top = g.iloc[0]
        stars.append(pd.DataFrame([{"task": task, "metric": "macro_f1", "encoder": top["encoder"],
                                    "aggregator": "none", "score": top["macro_f1"], "runner_up": g.iloc[1]["encoder"],
                                    "margin": top["macro_f1"] - g.iloc[1]["macro_f1"], "n_candidates": len(g)}]))
        sds.append(pd.DataFrame([{"task": task, "encoder": top["encoder"], "aggregator": "none", "n_seeds": 0,
                                  "metric_mean": top["macro_f1"], "seed_sd": float("nan")}]))
    return pd.concat(stars, ignore_index=True), pd.concat(sds, ignore_index=True)


def batch4b(e_star: pd.DataFrame, external_tasks: dict, always, early=("bcnb", "cptac_brca")) -> pd.DataFrame:
    """The encoders for each external cohort: e*_t of the tasks that it scores, and the encoders
    that run on every cohort. The latter on BCNB and CPTAC-BRCA have `batch` = 4a; every other row
    has `batch` = 4b."""
    star = dict(zip(e_star["task"], e_star["encoder"]))
    rows = []
    for cohort, tasks in external_tasks.items():
        need = {e: ["all external cohorts"] for e in always}
        for t in tasks:
            need.setdefault(star[t], []).append(t)
        for encoder, why in sorted(need.items()):
            rows.append({"cohort": cohort, "encoder": encoder, "reason": ", ".join(why),
                         "batch": "4a" if encoder in always and cohort in early else "4b"})
    return pd.DataFrame(rows)


def build_tables(cfg, pred_dir, tasks, encoders, aggregators, seeds, folds: dict, available=has_cache) -> pd.DataFrame:
    """The A0 cells of every task and encoder that has a packed cache. Stops at the first missing run."""
    rows = []
    for task in tasks:
        for encoder in encoders:
            if not available(cfg, task, encoder):
                continue
            for aggregator in aggregators:
                rows.append(a0_cell(cfg, pred_dir, task, encoder, aggregator, folds[task], seeds))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--encoders", nargs="+", default=["all"])
    parser.add_argument("--folds", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, help="default: the training_seeds of A0")
    parser.add_argument("--retrieval", help="the retrieval summary; 'none' leaves R1 and R2 out")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    pred_dir = cfg.output("predictions")
    tasks = list(cfg["training"]["tasks"]) if args.tasks == ["all"] else args.tasks
    encoders = list(cfg["cache_audit"]["embedding_dim"]) if args.encoders == ["all"] else args.encoders
    aggregators = list(cfg["training"]["aggregators"])
    seeds = args.seeds if args.seeds else list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    folds = {t: (list(range(n_folds(cfg, cfg["training"]["tasks"][t]["cohorts"]))) if args.folds == ["all"]
                 else [int(f) for f in args.folds]) for t in tasks}
    cells = build_tables(cfg, pred_dir, tasks, encoders, aggregators, seeds, folds)
    choice, e_star, seed_sd = choose(cells, aggregators, encoders)
    inputs = []
    if args.retrieval != "none":
        path = Path(args.retrieval) if args.retrieval else cfg.output("retrieval") / "summary.tsv"
        e_star, seed_sd = add_retrieval(e_star, seed_sd, pd.read_csv(path, sep="\t"), encoders)
        inputs.append(path)
    external = {c: [t for t in ts if t in set(e_star["task"])] for c, ts in cfg["analysis"]["external_tasks"].items()}
    always = list(cfg["external_encoders"])
    plan = batch4b(e_star, external, always)
    out.mkdir(parents=True)
    tables = {"a0_cells.tsv": cells, "aggregator_choice.tsv": choice, "e_star.tsv": e_star,
              "seed_sd.tsv": seed_sd, "batch4b_encoders.tsv": plan}
    for name, table in tables.items():
        table.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=inputs, config_path=cfg.path,
                         extra={"step": "select_a0", "split": INNER, "seeds": seeds,
                                "runs": int(len(cells)) * len(seeds)})
    print(e_star.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
