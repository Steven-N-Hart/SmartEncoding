"""T1 and T4 scored on the sensitivity labels (Methods, "Tasks and labels").

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.label_sensitivity --out $W/analysis/v1/label_sensitivity

The models are not fitted again. For each task of `label_sensitivity.tasks` it reads the A0 cell and the A1 cell of
`analysis.primary` at e*_t, as `aim1.analysis.primary` does, and keeps the patients that have a label in both columns
of the label table: the primary label of the task and its sensitivity label. A patient with a label in only one column
has no prediction (no primary label) or no sensitivity label, so the two sets can differ. Each cell is then scored twice
on the same patients and with the same resamples:

- `labels = primary`: the patients of the overlap with the label of the models. It shows what the smaller set does.
- `labels = sensitivity`: the same patients and scores, read against the sensitivity label.

Δ, its interval, the verdict and the flip rate come from `aim1.analysis.delta` and `aim1.analysis.flip`, unchanged.
The thresholds are those of the models, chosen on the primary label. `n_changed` is the number of patients
whose label differs between the two columns. `label_sensitivity.tsv` has one row for each task and label set.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bootstrap import Cell, resample_counts
from aim1.analysis.delta import a0_summary, delta
from aim1.analysis.flip import flip_rate
from aim1.analysis.primary import primary_cells
from aim1.analysis.tertiles import subset
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds


def relabel(cell: Cell, labels: pd.Series, classes) -> tuple[Cell, Cell]:
    """The cell of the patients that have a label in `labels` (indexed by patient), with the label of the models and
    with `labels`. A patient that `labels` does not list, or lists as missing, is left out."""
    cls = {str(c): i for i, c in enumerate(classes)}
    alt = pd.Series(cell.patients).map(labels.astype("string")).map(cls)
    keep = alt.notna().to_numpy()
    if not keep.any():
        raise ValueError("no patient of the cell has a sensitivity label")
    kept = subset(cell, keep)
    return kept, dataclasses.replace(kept, y=alt[keep].to_numpy(dtype=int))


def label_sensitivity_rows(cfg, pred_dir, task: str, encoder: str, aggregator: str, folds, a0_seeds, a1_seeds,
                           split: str, labels: pd.Series, hp: str | None = None) -> list[dict]:
    """The two rows of one task: the models' label and the sensitivity label, on the same patients."""
    a0, a1 = primary_cells(cfg, pred_dir, task, encoder, aggregator, folds, a0_seeds, a1_seeds, split, hp)
    classes = cfg["training"]["tasks"][task]["classes"]
    a0_p, a0_s = relabel(a0, labels, classes)
    a1_p, a1_s = relabel(a1, labels, classes)
    counts = resample_counts(a0_p, int(cfg["analysis"]["bootstrap_resamples"]))
    rows = []
    for name, x0, x1 in (("primary", a0_p, a1_p), ("sensitivity", a0_s, a1_s)):
        rows.append({"task": task, "encoder": encoder, "aggregator": aggregator, "split": split, "labels": name,
                     "n_cohort": len(a0.patients), "n_changed": int((a0_p.y != a0_s.y).sum()),
                     "n_positive": int((x0.y == 1).sum()),
                     **a0_summary(x0, cfg, counts), **delta(x0, x1, cfg, counts),
                     **flip_rate(x0, x1, cfg, "a0", counts)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--tasks", nargs="+", help="default: every task of label_sensitivity.tasks")
    parser.add_argument("--hp", help="one configuration for every fold; only for tests on the slice")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    section = cfg["label_sensitivity"]
    table_path = cfg.output("labels") / section["table"]
    e_path = cfg.output("a0") / "e_star.tsv"
    table = pd.read_parquet(table_path).set_index("patient_id")
    e_star = pd.read_csv(e_path, sep="\t")
    e_star = e_star[(e_star["aggregator"] != "none") & e_star["task"].isin(args.tasks or list(section["tasks"]))]
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a1_seeds = list(range(int(cfg["seeds"]["training_seeds"]["tier1"])))
    rows = []
    for r in e_star.itertuples():
        folds = range(n_folds(cfg, cfg["training"]["tasks"][r.task]["cohorts"]))
        rows += label_sensitivity_rows(cfg, cfg.output("predictions"), r.task, r.encoder, r.aggregator, folds,
                                       a0_seeds, a1_seeds, args.split, table[section["tasks"][r.task]], args.hp)
    result = pd.DataFrame(rows)
    out.mkdir(parents=True)
    dest = out / "label_sensitivity.tsv"
    result.to_csv(dest, sep="\t", index=False, float_format="%.6g")
    write_provenance(dest, inputs=[table_path, e_path], config_path=cfg.path,
                     extra={"step": "label_sensitivity", "split": args.split, "tasks": section["tasks"], "args": vars(args)})
    print(result[["task", "labels", "n_patients", "n_positive", "n_changed", "m_a0", "m_sparse", "delta", "delta_low",
                  "delta_high", "ni", "flip_rate"]].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
