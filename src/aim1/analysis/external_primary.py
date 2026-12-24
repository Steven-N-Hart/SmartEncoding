"""The external rows of Supplementary Table 13: A1 at 10 % of the tiles against A0, for each external cohort and task.

Run from the root of the repository, after `source configs/env.sh`, on the external scores of the final models
(`aim1.train.external_scores`):

    uv run python -m aim1.analysis.external_primary --finals $W/run_lists/v1/final_models_final.tsv \
        --power $W/analysis/v1/power/power_pairs.tsv --out $W/analysis/v1/external_primary

For each cohort of `analysis.external_tasks` and each of its tasks, it reads the final A0 models and the final A1 models
at the primary budget (`analysis.primary`) of the encoder and aggregator of e*_t (`$W/a0/v1/e_star.tsv`), needs
the same labelled patients in both (it stops if they differ), and writes `external_primary.tsv` with the columns of `primary_table.tsv`: A0 with its
interval, A1, Δ with its interval (`aim1.analysis.delta`, with the seed term) and the flip rate (`aim1.analysis.flip`).
A pair gets a non-inferiority verdict (`verdict` is `non-inferior` or `not shown`) only if its power in `power_pairs.tsv`
is at least `external_primary.min_power`; the other pairs are `estimate`. `ni` is the test of the interval alone. A pair
that has no A0 or no A1 model for the e*_t encoder is in `missing.tsv`, not in the table.

A cohort with few patients of one class can give a resample without a patient of a class (CPTAC-BRCA T8 has 9 of 120).
The metric is not defined for it. The resamples are shared by A0, A1 and the flip rate, and such a resample is dropped
from all of them; `resamples_kept` and `resamples_dropped` give the numbers (as `external_eagle.py`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import resample_counts, to_cell
from aim1.analysis.delta import a0_summary, delta
from aim1.analysis.external_eagle import labelled, read_scores
from aim1.analysis.flip import flip_rate
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.final_models import FinalSpec, read_finals


def model_specs(finals: list[FinalSpec], task: str, encoder: str, aggregator: str, arm: str, budget: str) -> list[FinalSpec]:
    return [f for f in finals if (f.task, f.encoder, f.aggregator, f.arm, f.budget) == (task, encoder, aggregator, arm, budget)]


def complete_resamples(y: np.ndarray, counts: np.ndarray, n_classes: int) -> np.ndarray:
    """The resamples in which every class has a patient."""
    return np.all([counts[:, y == c].sum(axis=1) > 0 for c in range(n_classes)], axis=0)


def pair_row(cfg, a0_frame: pd.DataFrame, a1_frame: pd.DataFrame, task: str) -> dict:
    classes = cfg["training"]["tasks"][task]["classes"]
    if labelled(a0_frame) != labelled(a1_frame):
        raise ValueError(f"{task}: A0 and A1 do not have the same labelled patients "
                         f"(only A0: {len(labelled(a0_frame) - labelled(a1_frame))}, "
                         f"only A1: {len(labelled(a1_frame) - labelled(a0_frame))})")
    a0, a1 = to_cell(a0_frame, classes), to_cell(a1_frame, classes)
    counts = resample_counts(a0, int(cfg["analysis"]["bootstrap_resamples"]))
    keep = complete_resamples(a0.y, counts, len(classes))
    counts = counts[keep]
    return {**a0_summary(a0, cfg, counts), **delta(a0, a1, cfg, counts), **flip_rate(a0, a1, cfg, "a0", counts),
            "resamples_kept": int(keep.sum()), "resamples_dropped": int((~keep).sum())}


def verdict(row: dict, power: float, min_power: float) -> str:
    if not power >= min_power:
        return "estimate"
    return "non-inferior" if row["ni"] else "not shown"


def table(cfg, finals: list[FinalSpec], e_star: pd.DataFrame, power: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = cfg["analysis"]
    budget = seed_rule.budget(fraction=float(a["primary"]["fraction"]))
    min_power = float(cfg["external_primary"]["min_power"])
    rows, missing = [], []
    for cohort, tasks in a["external_tasks"].items():
        for task in tasks:
            e = e_star[(e_star["task"] == task) & (e_star["aggregator"] != "none")]
            if e.empty:
                missing.append({"cohort": cohort, "task": task, "reason": "no e*_t"})
                continue
            encoder, aggregator = e["encoder"].iloc[0], e["aggregator"].iloc[0]
            a0 = model_specs(finals, task, encoder, aggregator, "A0", "all")
            a1 = model_specs(finals, task, encoder, aggregator, a["primary"]["arm"], budget)
            if not a0 or not a1:
                missing.append({"cohort": cohort, "task": task, "reason": f"no {'A0' if not a0 else 'A1'} model of {encoder}"})
                continue
            row = pair_row(cfg, read_scores(cfg, a0, cohort), read_scores(cfg, a1, cohort), task)
            p = power[(power["task"] == task) & (power["cohort"] == cohort)]["power"]
            pw = float(p.iloc[0]) if len(p) else float("nan")
            rows.append({"cohort": cohort, "task": task, "encoder": encoder, "aggregator": aggregator, "split": "external",
                         **row, "power": pw, "min_power": min_power, "verdict": verdict(row, pw, min_power)})
    return pd.DataFrame(rows), pd.DataFrame(missing, columns=["cohort", "task", "reason"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--finals", required=True, help="the run list of the final models (final_models_final.tsv)")
    parser.add_argument("--power", required=True, help="power_pairs.tsv of aim1.analysis.power (with the seed term)")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    result, missing = table(cfg, read_finals(args.finals), pd.read_csv(path, sep="\t"), pd.read_csv(args.power, sep="\t"))
    out.mkdir(parents=True)
    for name, frame in {"external_primary.tsv": result, "missing.tsv": missing}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=[path, Path(args.finals), Path(args.power)], config_path=cfg.path,
                         extra={"step": "external_primary", "split": "external"})
    print(result[["cohort", "task", "encoder", "m_a0", "m_sparse", "delta", "delta_low", "delta_high", "power", "verdict",
                  "flip_rate"]].round(4).to_string(index=False))
    if len(missing):
        print("missing:\n" + missing.to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
