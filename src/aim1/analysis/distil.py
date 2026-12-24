"""The distillation interaction (Supplementary Methods, "Distillation and selection";
Supplementary Note 2, Supplementary Table 10 and Supplementary Fig. 5).

Run from the root of the repository, after `source configs/env.sh`, on the outer-test predictions:

    uv run python -m aim1.analysis.distil --out $W/analysis/v1/distil

For each TCGA-BRCA task and each fraction budget φ, with the teacher (Prov-GigaPath) and the student
(GigaPath-Flash) of `analysis.distillation`, each with the aggregator chosen for it on
inner validation (`$W/a0/v1/aggregator_choice.tsv`) and the configuration that the A0 search selected for each fold,
it reads four cells on the same patients: the teacher's A0, the teacher's arm at φ, the student's A0
and the student's arm at φ (arm and regime of `analysis.distillation`). Every Δ is against the
teacher's A0, as the Supplementary Methods define it:

- `d_student_all`: Δ(student, 100 %) = M(student, A0) - M(teacher, A0)
- `d_teacher`: Δ(teacher, φ); `d_student`: Δ(student, φ); `d_student_own`: the student's arm against
  its own A0
- `interaction`: Δ(student, φ) - [Δ(student, 100 %) + Δ(teacher, φ)]
  = [M(student, φ) - M(student, A0)] - [M(teacher, φ) - M(teacher, A0)]. If the losses add, its
  interval includes zero.

Each value has the interval of `aim1.analysis.delta`: the paired patient bootstrap
(`aim1.analysis.bootstrap`, the same resamples for the four cells of a task) and the seed term:
the sum of the seed variances of the cells in the value. The row `task = mean` is the mean
over the tasks: resample i of the mean is the mean of resample i of each task, and its seed
variance is the sum of the tasks' seed variances divided by the square of the number of tasks. Supplementary Table 10 shows `analysis.distillation.table_fraction`; Supplementary Fig. 5 shows every fraction.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import Cell, cell_metric, check_paired, interval, read_cell, resample_counts, run_keys
from aim1.analysis.delta import seed_variance
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp

TERMS = {   # value: (+cells, -cells), with t = teacher, s = student, 0 = A0, p = the arm at φ
    "d_student_all": (["s0"], ["t0"]),
    "d_teacher": (["tp"], ["t0"]),
    "d_student": (["sp"], ["t0"]),
    "d_student_own": (["sp"], ["s0"]),
    "interaction": (["sp", "t0"], ["s0", "tp"]),
}


def read_four(cfg, pred_dir, task: str, aggregators: dict[str, str], budget: str, split: str, folds,
              a0_seeds, sparse_seeds) -> dict[str, Cell]:
    """The four cells of one task and budget: t0, tp, s0 and sp."""
    d = cfg["analysis"]["distillation"]
    classes = cfg["training"]["tasks"][task]["classes"]
    cells = {}
    for role, encoder in (("t", d["teacher"]), ("s", d["student"])):
        agg = aggregators[encoder]
        hps = {int(f): best_hp(Path(pred_dir), cfg, task, encoder, agg, int(f)) for f in folds}
        cells[f"{role}0"] = read_cell(pred_dir, run_keys(task, encoder, agg, "A0", "all", "none", hps, a0_seeds),
                                      split, classes)
        cells[f"{role}p"] = read_cell(pred_dir, run_keys(task, encoder, agg, d["arm"], budget, d["regime"], hps,
                                                         sparse_seeds), split, classes)
    for c in ("tp", "s0", "sp"):
        check_paired(cells["t0"], cells[c])
    return cells


def task_terms(cells: dict[str, Cell], resamples: int) -> dict[str, dict]:
    """The point value, the patient resamples and the seed variance of each value of one task."""
    counts = resample_counts(cells["t0"], resamples)
    ones = np.ones(len(cells["t0"].patients))
    point = {k: float(cell_metric(c, ones)[0]) for k, c in cells.items()}
    boot = {k: cell_metric(c, counts) for k, c in cells.items()}
    var = {k: seed_variance(c) for k, c in cells.items()}
    out = {}
    for name, (plus, minus) in TERMS.items():
        out[name] = {"value": sum(point[k] for k in plus) - sum(point[k] for k in minus),
                     "boot": sum(boot[k] for k in plus) - sum(boot[k] for k in minus),
                     "seed_var": sum(var[k] for k in plus + minus)}
    return out


def summarise(name: str, value: float, boot: np.ndarray, seed_var: float, cfg, key: str) -> dict:
    """A value with its interval; the seed term as in `aim1.analysis.delta.with_seed_term`."""
    a = cfg["analysis"]
    if a["seed_variance_in_interval"] and np.isfinite(seed_var):
        boot = boot + np.sqrt(seed_var) * seed_rule.rng("seed_variance", bag=key, seed_index=0).standard_normal(len(boot))
    low, high = interval(boot, float(a["ci_level"]))
    return {f"{name}": value, f"{name}_low": low, f"{name}_high": high}


def distil_rows(cfg, per_task: dict[str, dict[str, dict]], budget: str, split: str) -> list[dict]:
    """One row for each task and one for their mean, at one budget."""
    rows = []
    for task, terms in per_task.items():
        row = {"task": task, "budget": budget, "split": split}
        for name, t in terms.items():
            key = f"distil:{split}:{budget}:{task}:{name}"
            row.update(summarise(name, t["value"], t["boot"], t["seed_var"], cfg, key))
        rows.append(row)
    row = {"task": "mean", "budget": budget, "split": split}
    k = len(per_task)
    for name in TERMS:
        value = float(np.mean([terms[name]["value"] for terms in per_task.values()]))
        boot = np.mean([terms[name]["boot"] for terms in per_task.values()], axis=0)
        seed_var = float(sum(terms[name]["seed_var"] for terms in per_task.values()) / k ** 2)
        row.update(summarise(name, value, boot, seed_var, cfg, f"distil:{split}:{budget}:mean:{name}"))
    rows.append(row)
    return rows


def tcga_tasks(cfg) -> list[str]:
    return [t for t, v in cfg["training"]["tasks"].items() if list(v["cohorts"]) == ["tcga_brca"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--choice", help="default: paths.outputs.a0/aggregator_choice.tsv")
    parser.add_argument("--tasks", nargs="+", help="default: every TCGA-BRCA task")
    parser.add_argument("--budgets", nargs="+", help="default: every fraction budget (budgets.fractions)")
    parser.add_argument("--a0-seeds", nargs="+", type=int, help="default: seeds.training_seeds.a0")
    parser.add_argument("--sparse-seeds", nargs="+", type=int, help="default: seeds.training_seeds.other_sparse")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.choice) if args.choice else cfg.output("a0") / "aggregator_choice.tsv"
    choice = pd.read_csv(path, sep="\t")
    tasks = args.tasks or tcga_tasks(cfg)
    budgets = args.budgets or [seed_rule.budget(fraction=float(f)) for f in cfg["budgets"]["fractions"]]
    s = cfg["seeds"]["training_seeds"]
    a0_seeds = args.a0_seeds or list(range(int(s["a0"])))
    sparse_seeds = args.sparse_seeds or list(range(int(s["other_sparse"])))
    d = cfg["analysis"]["distillation"]
    resamples = int(cfg["analysis"]["bootstrap_resamples"])
    rows = []
    for budget in budgets:
        per_task = {}
        for task in tasks:
            aggs = {e: choice[(choice["task"] == task) & (choice["encoder"] == e)]["aggregator"].iloc[0]
                    for e in (d["teacher"], d["student"])}
            folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
            cells = read_four(cfg, cfg.output("predictions"), task, aggs, budget, args.split, folds, a0_seeds,
                              sparse_seeds)
            per_task[task] = task_terms(cells, resamples)
        rows += distil_rows(cfg, per_task, budget, args.split)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True)
    table.to_csv(out / "distil.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "distil.tsv", inputs=[path], config_path=cfg.path,
                     extra={"step": "distil", "split": args.split, "tasks": tasks, "budgets": budgets,
                            "a0_seeds": a0_seeds, "sparse_seeds": sparse_seeds})
    print(table[table["task"] == "mean"][["budget", "d_teacher", "d_student", "d_student_all", "interaction",
                                          "interaction_low", "interaction_high"]].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
