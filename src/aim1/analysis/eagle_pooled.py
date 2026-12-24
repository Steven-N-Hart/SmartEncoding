"""EAGLE minus A0 of Virchow2, for each task and pooled (Supplementary Table 8, Fig. 5c).

Run from the root of the repository, after `source configs/env.sh`, on the outer-test predictions:

    uv run python -m aim1.analysis.eagle_pooled --out $W/analysis/v1/eagle_pooled

`aim1.analysis.contrasts --only eagle` gives the difference for each trained task, without a pooled row.
This file gives the same rows for the tasks, with the same resamples and seeds, and two pooled rows,
`task = pooled` and `task = pooled_focal`:

- `pooled`: the mean of the differences over the tumor-intrinsic tasks (`analysis.contrasts.pooled_tasks`);
- `pooled_focal`: the mean over the focal tasks, the trained tasks that `analysis.h1a.tissue_wide` does not list.

A pooled value, its interval and its seed term follow `aim1.analysis.contrasts.pooled`: resample i of the mean is the
mean of resample i of each task, and its seed variance is the sum over the tasks divided by the square of their number.
The comparator is A0 of Virchow2 with the aggregator chosen for the task on inner validation, not A0 at e*_t.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from aim1.analysis.bootstrap import read_cell, run_keys
from aim1.analysis.contrasts import difference, hps_of, pooled
from aim1.analysis.distil import summarise
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output


def task_differences(cfg, pred_dir, choice: pd.DataFrame, split: str) -> dict[str, dict]:
    """EAGLE head minus A0 of Virchow2 for each trained task: the value, the resamples and the seed variance."""
    e, s = cfg["eagle_heads"], cfg["seeds"]["training_seeds"]
    resamples = int(cfg["analysis"]["bootstrap_resamples"])
    out = {}
    for task in cfg["training"]["tasks"]:
        classes = cfg["training"]["tasks"][task]["classes"]
        agg = choice[(choice["task"] == task) & (choice["encoder"] == e["encoder"])]["aggregator"].iloc[0]
        a0 = read_cell(pred_dir, run_keys(task, e["encoder"], agg, "A0", "all", "none",
                                          hps_of(cfg, pred_dir, task, e["encoder"], agg), range(int(s["a0"]))),
                       split, classes)
        head = read_cell(pred_dir, run_keys(task, e["encoder"], e["aggregator"], e["arm"], e["budget"], e["regime"],
                                            hps_of(cfg, pred_dir, task, e["encoder"], e["aggregator"]),
                                            range(int(s["eagle"]))), split, classes)
        out[task] = difference(head, a0, resamples)
    return out


def families(cfg) -> dict[str, list[str]]:
    """The tasks of each pooled row: the tumor-intrinsic tasks and the focal tasks."""
    trained = list(cfg["training"]["tasks"])
    tissue_wide = set(cfg["analysis"]["h1a"]["tissue_wide"])
    return {"pooled": [t for t in cfg["analysis"]["contrasts"]["pooled_tasks"] if t in trained],
            "pooled_focal": [t for t in trained if t not in tissue_wide]}


def rows(cfg, diffs: dict[str, dict], split: str) -> list[dict]:
    budget = cfg["eagle_heads"]["budget"]
    out = [{"contrast": "EAGLE-A0", "budget": budget, "task": task, "split": split,
            **summarise("diff", d["value"], d["boot"], d["seed_var"], cfg, f"contrast:{split}:EAGLE:{task}")}
           for task, d in diffs.items()]
    for name, tasks in families(cfg).items():
        if not tasks or any(t not in diffs for t in tasks):
            raise ValueError(f"{name}: no tasks, or a task without a difference ({tasks})")
        d = pooled([diffs[t] for t in tasks])
        out.append({"contrast": "EAGLE-A0", "budget": budget, "task": name, "split": split,
                    **summarise("diff", d["value"], d["boot"], d["seed_var"], cfg, f"contrast:{split}:EAGLE:{name}")})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = cfg.output("a0") / "aggregator_choice.tsv"
    choice = pd.read_csv(path, sep="\t")
    table = pd.DataFrame(rows(cfg, task_differences(cfg, cfg.output("predictions"), choice, args.split), args.split))
    out.mkdir(parents=True)
    table.to_csv(out / "eagle.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "eagle.tsv", inputs=[path], config_path=cfg.path, extra={"step": "eagle_pooled", "split": args.split})
    print(table.round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
