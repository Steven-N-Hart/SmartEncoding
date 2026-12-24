"""EAGLE minus A0 of Virchow2 on the external cohorts, on the slides that both have.

Run from the root of the repository, after `source configs/env.sh`, on the external scores of the final
models and EAGLE heads (`aim1.train.external_scores`):

    uv run python -m aim1.analysis.external_eagle --finals $W/run_lists/v1/final_models_final.tsv \\
        --eagle-finals $W/run_lists/v1/eagle_final.tsv --out $W/analysis/v1/external_eagle

For each external cohort that EAGLE scored (`eagle_external.output`) and each task that both arms have, the difference
is the AUROC of the EAGLE heads (run list `--eagle-finals`) minus the AUROC of the final A0 models of Virchow2
(run list `--finals`). EAGLE does not run on the slides of `eagle_external.skipped_slides`. Both arms are
restricted to the labelled patients that both have a score for, so that the pair stays paired. The arms may differ
only by those slides: any other missing patient stops the run; the table gives the
number of patients of each arm before the restriction and the number after it. The resamples and the seed term follow
`aim1.analysis.contrasts.difference` and `aim1.analysis.distil.summarise`.

A cohort with few patients of one class can give a resample that has no patient of a class (CPTAC-BRCA T8 has 9 of 120).
The metric is not defined for it, and `contrasts.difference` stops. Here `paired_difference` drops such a resample
from both arms (the resamples are shared) and the table gives the number of resamples that were kept and dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import numpy as np

from aim1.analysis.bootstrap import Cell, cell_metric, check_paired, resample_counts, to_cell
from aim1.analysis.delta import seed_variance
from aim1.analysis.distil import summarise
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.external_scores import ScoreSpec, prediction_path
from aim1.train.final_models import read_finals

SPLIT = "external"


def read_scores(cfg, finals, cohort: str) -> pd.DataFrame:
    """The external rows of one arm and task: every seed of its final models on one cohort."""
    frames = []
    for f in finals:
        path = prediction_path(cfg, ScoreSpec(cohort, f))
        if not path.is_file():
            raise FileNotFoundError(f"no external scores for the run {f.key} on {cohort}")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def labelled(frame: pd.DataFrame) -> set:
    return set(frame.loc[frame["y_true"].notna(), "patient_id"])


def restrict(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The labelled rows of both arms for the patients that both have."""
    keep = labelled(a) & labelled(b)
    return a[a["patient_id"].isin(keep)], b[b["patient_id"].isin(keep)]


def paired_difference(a: Cell, b: Cell, resamples: int) -> dict:
    """M(a) - M(b) on the same patients, as `contrasts.difference`, from the resamples in which every class has a patient.
    `dropped` is the number of resamples without one."""
    check_paired(a, b)
    counts = resample_counts(b, resamples)
    keep = np.all([counts[:, b.y == c].sum(axis=1) > 0 for c in range(b.scores.shape[2])], axis=0)
    ones = np.ones(len(b.patients))
    return {"value": float(cell_metric(a, ones)[0] - cell_metric(b, ones)[0]),
            "boot": cell_metric(a, counts[keep]) - cell_metric(b, counts[keep]),
            "seed_var": seed_variance(a) + seed_variance(b), "dropped": int((~keep).sum())}


def task_difference(cfg, finals_a0, finals_eagle, cohort: str, task: str) -> dict:
    classes = cfg["training"]["tasks"][task]["classes"]
    a0 = read_scores(cfg, [f for f in finals_a0 if f.task == task], cohort)
    eagle = read_scores(cfg, [f for f in finals_eagle if f.task == task], cohort)
    n = {"n_eagle": len(labelled(eagle)), "n_a0": len(labelled(a0))}
    skipped = set(cfg["eagle_external"].get("skipped_slides", {}).get(cohort, []))
    lost = labelled(a0) - labelled(eagle)
    if lost - skipped or labelled(eagle) - labelled(a0):
        raise ValueError(f"{cohort} {task}: the arms differ by more than the skipped slides "
                         f"(only A0: {sorted(lost - skipped)}, only EAGLE: {sorted(labelled(eagle) - labelled(a0))})")
    eagle, a0 = restrict(eagle, a0)
    n["n_both"] = len(labelled(a0))
    if n["n_both"] == 0:
        raise ValueError(f"{cohort} {task}: no labelled patient has a score from both arms")
    return {**paired_difference(to_cell(eagle, classes), to_cell(a0, classes), int(cfg["analysis"]["bootstrap_resamples"])), **n}


def comparison_tasks(cfg, finals_a0, finals_eagle, cohort: str) -> list[str]:
    """The tasks of the cohort that have EAGLE heads and A0 models of Virchow2."""
    tasks = cfg["analysis"]["external_tasks"][cohort]
    return [t for t in tasks if any(f.task == t for f in finals_eagle) and any(f.task == t for f in finals_a0)]


def table(cfg, finals_a0, finals_eagle) -> pd.DataFrame:
    rows = []
    for cohort in cfg["eagle_external"]["output"]:
        for task in comparison_tasks(cfg, finals_a0, finals_eagle, cohort):
            d = task_difference(cfg, finals_a0, finals_eagle, cohort, task)
            rows.append({"contrast": "EAGLE-A0", "cohort": cohort, "task": task, "split": SPLIT,
                         "n_eagle": d["n_eagle"], "n_a0": d["n_a0"], "n_both": d["n_both"],
                         "resamples_kept": len(d["boot"]), "resamples_dropped": d["dropped"],
                         **summarise("diff", d["value"], d["boot"], d["seed_var"], cfg,
                                     f"contrast:{SPLIT}:EAGLE:{cohort}:{task}")})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--eagle-finals", required=True, help="the run list of the final heads (eagle_final.tsv)")
    parser.add_argument("--finals", required=True, help="the run list of the final models (final_models_final.tsv)")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    a0 = [f for f in read_finals(args.finals) if f.arm == "A0" and f.encoder == cfg["eagle_heads"]["encoder"]]
    eagle = read_finals(args.eagle_finals)
    result = table(cfg, a0, eagle)
    out.mkdir(parents=True)
    result.to_csv(out / "external_eagle.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "external_eagle.tsv", inputs=[Path(args.finals), Path(args.eagle_finals)], config_path=cfg.path,
                     extra={"step": "external_eagle", "split": SPLIT, "skipped_slides": cfg["eagle_external"]["skipped_slides"]})
    print(result.round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
