"""The paired contrasts of Supplementary Table 8 and Fig. 5b (main text, "Selectors add little
beyond finding tumor").

Run from the root of the repository, after `source configs/env.sh`, on the outer-test predictions:

    uv run python -m aim1.analysis.contrasts --out $W/analysis/v1/contrasts

- Arm contrasts (`analysis.contrasts`): for each pair (A, B), count budget and trained task, the
  difference M(A) - M(B) at e*_t with its chosen aggregator (`e_star.tsv`), both arms in the primary
  regime with the seeds of `seeds.training_seeds.other_sparse` and the configuration that the A0
  search selected for each fold. The row `task = pooled` is the mean over `pooled_tasks`, the
  tumor-intrinsic tasks (T2 to T9).
- EAGLE: for each trained task, the EAGLE task head (`eagle_heads`, the seeds of
  `seeds.training_seeds.eagle`) against A0 of Virchow2 with the
  aggregator chosen for it on inner validation, with the configuration that the A0 search selected for each fold.

Each value has the interval of `aim1.analysis.delta`: the paired patient bootstrap and the seed term
(the seed variances of both cells). The pooled mean follows `aim1.analysis.distil`:
resample i of the mean is the mean of resample i of each task, and its seed variance is the sum
over the tasks divided by the square of their number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bootstrap import Cell, cell_metric, check_paired, read_cell, resample_counts, run_keys
from aim1.analysis.delta import seed_variance
from aim1.analysis.distil import summarise
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp


def difference(a: Cell, b: Cell, resamples: int) -> dict:
    """M(a) - M(b) on the same patients: the value, the patient resamples and the seed variance."""
    check_paired(a, b)
    counts = resample_counts(b, resamples)
    ones = np.ones(len(b.patients))
    return {"value": float(cell_metric(a, ones)[0] - cell_metric(b, ones)[0]),
            "boot": cell_metric(a, counts) - cell_metric(b, counts), "seed_var": seed_variance(a) + seed_variance(b)}


def pooled(diffs: list[dict]) -> dict:
    """The mean of the differences of several tasks."""
    return {"value": float(np.mean([d["value"] for d in diffs])), "boot": np.mean([d["boot"] for d in diffs], axis=0),
            "seed_var": float(sum(d["seed_var"] for d in diffs) / len(diffs) ** 2)}


def hps_of(cfg, pred_dir, task: str, encoder: str, aggregator: str) -> dict[int, str]:
    folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
    return {f: best_hp(Path(pred_dir), cfg, task, encoder, aggregator, f) for f in folds}


def arm_rows(cfg, pred_dir, e_star: pd.DataFrame, split: str) -> list[dict]:
    c = cfg["analysis"]["contrasts"]
    seeds = list(range(int(cfg["seeds"]["training_seeds"]["other_sparse"])))
    resamples = int(cfg["analysis"]["bootstrap_resamples"])
    rows = []
    for (arm_a, arm_b) in c["pairs"]:
        for budget in c["budgets"]:
            diffs = {}
            for r in e_star.itertuples(index=False):
                if r.aggregator == "none" or r.task not in cfg["training"]["tasks"]:
                    continue
                classes = cfg["training"]["tasks"][r.task]["classes"]
                hps = hps_of(cfg, pred_dir, r.task, r.encoder, r.aggregator)
                cells = [read_cell(pred_dir, run_keys(r.task, r.encoder, r.aggregator, arm, budget, "primary", hps,
                                                      seeds), split, classes) for arm in (arm_a, arm_b)]
                diffs[r.task] = difference(*cells, resamples)
            name = f"{arm_a}-{arm_b}"
            for task, d in [*diffs.items(), ("pooled", pooled([diffs[t] for t in c["pooled_tasks"] if t in diffs]))]:
                rows.append({"contrast": name, "budget": budget, "task": task, "split": split,
                             **summarise("diff", d["value"], d["boot"], d["seed_var"], cfg,
                                         f"contrast:{split}:{name}:{budget}:{task}")})
    return rows


def eagle_rows(cfg, pred_dir, choice: pd.DataFrame, split: str) -> list[dict]:
    e = cfg["eagle_heads"]
    s = cfg["seeds"]["training_seeds"]
    resamples = int(cfg["analysis"]["bootstrap_resamples"])
    rows = []
    for task in cfg["training"]["tasks"]:
        classes = cfg["training"]["tasks"][task]["classes"]
        agg = choice[(choice["task"] == task) & (choice["encoder"] == e["encoder"])]["aggregator"].iloc[0]
        a0 = read_cell(pred_dir, run_keys(task, e["encoder"], agg, "A0", "all", "none",
                                          hps_of(cfg, pred_dir, task, e["encoder"], agg), range(int(s["a0"]))),
                       split, classes)
        head = read_cell(pred_dir, run_keys(task, e["encoder"], e["aggregator"], e["arm"], e["budget"], e["regime"],
                                            hps_of(cfg, pred_dir, task, e["encoder"], e["aggregator"]),
                                            range(int(s["eagle"]))), split, classes)
        d = difference(head, a0, resamples)
        rows.append({"contrast": "EAGLE-A0", "budget": e["budget"], "task": task, "split": split,
                     **summarise("diff", d["value"], d["boot"], d["seed_var"], cfg, f"contrast:{split}:EAGLE:{task}")})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--only", choices=["arms", "eagle"], help="default: both")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    paths = [cfg.output("a0") / "e_star.tsv", cfg.output("a0") / "aggregator_choice.tsv"]
    e_star, choice = (pd.read_csv(p, sep="\t") for p in paths)
    pred_dir = cfg.output("predictions")
    rows = []
    if args.only in (None, "arms"):
        rows += arm_rows(cfg, pred_dir, e_star, args.split)
    if args.only in (None, "eagle"):
        rows += eagle_rows(cfg, pred_dir, choice, args.split)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True)
    table.to_csv(out / "contrasts.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "contrasts.tsv", inputs=paths, config_path=cfg.path,
                     extra={"step": "contrasts", "split": args.split, "only": args.only})
    print(table[table["task"].isin(["pooled"]) | (table["contrast"] == "EAGLE-A0")].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
