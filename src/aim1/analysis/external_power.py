"""The power of each external pair for the patients that were scored.

Run from the root of the repository, after `source configs/env.sh` and before `aim1.analysis.external_primary`:

    uv run python -m aim1.analysis.external_power --finals $W/run_lists/v1/final_models_final.tsv \
        --power-r $W/analysis/v1/power_r/power_r.tsv --out $W/analysis/v1/external_power

`aim1.analysis.power` counts the labelled patients of the label table of a cohort. A cohort can be scored on fewer
patients: BCNB is scored on the 218 patients of its official test split, and HEROHE on 504 of 510 labelled
slides for EAGLE. This file gives the same rows as `power_pairs.tsv`, with the same planning values (the A0
metric, r, the standard error and the seed term of `power_r.tsv`) and the same rules
(`aim1.analysis.power.pair_row`), for the class counts of the patients that the final A0 models of the e*_t encoder of
the task scored (`external_scores`). It has one row for each external cohort and task, and no TCGA-BRCA row.
`external_power.tsv` has the columns of `power_pairs.tsv`, so `external_primary --power` reads it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bootstrap import to_cell
from aim1.analysis.external_eagle import read_scores
from aim1.analysis.external_primary import model_specs
from aim1.analysis.power import COLUMNS, pair_row, seed_variance
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.final_models import FinalSpec, read_finals


def scored_counts(cfg, specs: list[FinalSpec], cohort: str, task: str) -> np.ndarray:
    """The patients of each class of the task among the labelled patients that the models scored."""
    classes = cfg["training"]["tasks"][task]["classes"]
    cell = to_cell(read_scores(cfg, specs, cohort), classes)
    return np.bincount(cell.y, minlength=len(classes))


def table(cfg, finals: list[FinalSpec], e_star: pd.DataFrame, power_r: pd.DataFrame, sims: int = 400,
          resamples: int = 500) -> pd.DataFrame:
    rows = []
    for cohort, tasks in cfg["analysis"]["external_tasks"].items():
        for task in tasks:
            e = e_star[(e_star["task"] == task) & (e_star["aggregator"] != "none")]
            r = power_r[power_r["task"] == task]
            if e.empty or r.empty:
                continue
            specs = model_specs(finals, task, e["encoder"].iloc[0], e["aggregator"].iloc[0], "A0", "all")
            if not specs:
                continue
            p = r.iloc[0]
            rows.append(pair_row(cfg, task, cohort, float(p["m_a0"]), float(p["r"]), scored_counts(cfg, specs, cohort, task),
                                 sims, resamples, float(p["se_delta"]), int(p["n_patients"]), seed_variance(cfg, p)))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--finals", required=True, help="the run list of the final models (final_models_final.tsv)")
    parser.add_argument("--power-r", required=True, help="power_r.tsv of aim1.analysis.power_r")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    parser.add_argument("--sims", type=int, default=400, help="datasets for the simulated power of T5")
    parser.add_argument("--resamples", type=int, default=500, help="bootstrap resamples in each simulated dataset")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    result = table(cfg, read_finals(args.finals), pd.read_csv(path, sep="\t"), pd.read_csv(args.power_r, sep="\t"),
                   args.sims, args.resamples)
    out.mkdir(parents=True)
    result.to_csv(out / "external_power.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "external_power.tsv", inputs=[path, Path(args.finals), Path(args.power_r)], config_path=cfg.path,
                     extra={"step": "external_power", "sims": args.sims, "resamples": args.resamples})
    print(result[["task", "cohort", "n_patients", "class_counts", "method", "power", "power_measured_se"]].round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
