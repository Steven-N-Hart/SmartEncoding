"""Δ of A1 against the budget on an external cohort, for the transfer figure (Supplementary Fig. 2b: BCNB
biopsies against TCGA-BRCA resections).

Run from the root of the repository, after `source configs/env.sh`, on the external scores of the final models
(`aim1.train.external_scores`) and the cells of the run matrix (`aim1.analysis.cells`):

    uv run python -m aim1.analysis.external_curves --finals $W/run_lists/v1/final_models_final.tsv \
        --cells $W/analysis/v1/cells/cells.tsv --out $W/analysis/v1/external_curves

For each task of `analysis.external_tasks` of the cohort (`--cohort`, BCNB by default) and each budget of `budgets`
(the fractions and the counts), Δ is the AUROC or macro-F1 of the final A1 models minus that of the final A0 models, on
the labelled patients of the cohort, with the encoder and aggregator of e*_t (as `aim1.analysis.external_primary`). The
row `task = mean` is the mean of Δ over the tasks. Its interval comes from one patient resample of the cohort that all
tasks share (the tasks score the same patients); a resample in which a task has no patient of a class is dropped for
every task. The seed term is the sum of the seed variances of the tasks divided by the square of their number, as in
`aim1.analysis.distil`. A task row has the interval of its own cell, from the same resamples that keep its classes.

The TCGA-BRCA rows are the same tasks from `cells.tsv` (A1 of the primary regime at e*_t, outer test): the task rows
as they are, and a `mean` row with the mean of Δ and of the median number of tiles, without an interval.

Output: `external_curves.tsv` in a new directory, with provenance. One row for each cohort, task, and budget; `kind` is
`fraction` or `count` and `value` is the fraction or the count of the budget. `median_tiles` is the median number of
tiles of the sparse bags (of the mean row: the mean of the tasks).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import Cell, cell_metric, check_paired, to_cell
from aim1.analysis.delta import delta, seed_variance
from aim1.analysis.distil import summarise
from aim1.analysis.external_eagle import read_scores
from aim1.analysis.external_primary import complete_resamples, model_specs
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.final_models import FinalSpec, read_finals

COLUMNS = ["cohort", "task", "budget", "kind", "value", "n_patients", "delta", "delta_low", "delta_high", "median_tiles",
           "resamples_kept", "resamples_dropped"]


def budget_list(cfg) -> list[str]:
    b = cfg["budgets"]
    return [seed_rule.budget(fraction=float(f)) for f in b["fractions"]] + [seed_rule.budget(count=int(c)) for c in b["counts"]]


def budget_kind(budget: str) -> tuple[str, float]:
    return ("fraction", float(budget[1:])) if budget[0] == "f" else ("count", float(budget[1:]))


def read_task(cfg, finals: list[FinalSpec], e_star: pd.DataFrame, cohort: str, task: str, budgets: list[str]):
    """The A0 cell and the A1 cell of each budget of one task, at e*_t."""
    e = e_star[(e_star["task"] == task) & (e_star["aggregator"] != "none")]
    if e.empty:
        raise ValueError(f"{task}: no e*_t")
    encoder, aggregator = e["encoder"].iloc[0], e["aggregator"].iloc[0]
    classes = cfg["training"]["tasks"][task]["classes"]
    arm = cfg["analysis"]["primary"]["arm"]
    specs = model_specs(finals, task, encoder, aggregator, "A0", "all")
    if not specs:
        raise ValueError(f"{task}: no A0 model of {encoder}")
    a0 = to_cell(read_scores(cfg, specs, cohort), classes)
    sparse = {}
    for b in budgets:
        specs = model_specs(finals, task, encoder, aggregator, arm, b)
        if not specs:
            raise ValueError(f"{task}: no {arm} model of {encoder} at {b}")
        sparse[b] = to_cell(read_scores(cfg, specs, cohort), classes)
        check_paired(a0, sparse[b])
    return a0, sparse


def shared_counts(cfg, cohort: str, a0s: dict[str, Cell]) -> dict[str, np.ndarray]:
    """(B, P_t) patient counts of each task from one resample of the patients that any task has."""
    patients = sorted({p for c in a0s.values() for p in c.patients})
    n = len(patients)
    rng = seed_rule.rng("bootstrap", cohort=cohort, bag="external_curves", seed_index=0)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=int(cfg["analysis"]["bootstrap_resamples"])).astype(float)
    column = {p: i for i, p in enumerate(patients)}
    return {t: counts[:, [column[p] for p in c.patients]] for t, c in a0s.items()}


def cohort_rows(cfg, finals: list[FinalSpec], e_star: pd.DataFrame, cohort: str, tasks: list[str]) -> list[dict]:
    budgets = budget_list(cfg)
    cells = {t: read_task(cfg, finals, e_star, cohort, t, budgets) for t in tasks}
    counts = shared_counts(cfg, cohort, {t: c[0] for t, c in cells.items()})
    complete = {t: complete_resamples(c[0].y, counts[t], len(cfg["training"]["tasks"][t]["classes"])) for t, c in cells.items()}
    keep_all = np.logical_and.reduce(list(complete.values()))
    rows = []
    for b in budgets:
        kind, value = budget_kind(b)
        terms = {}
        for t, (a0, sparse) in cells.items():
            d = delta(a0, sparse[b], cfg, counts[t][complete[t]])
            rows.append({"cohort": cohort, "task": t, "budget": b, "kind": kind, "value": value, "n_patients": len(a0.patients),
                         "delta": d["delta"], "delta_low": d["delta_low"], "delta_high": d["delta_high"],
                         "median_tiles": d["median_tiles"], "resamples_kept": int(complete[t].sum()),
                         "resamples_dropped": int((~complete[t]).sum())})
            terms[t] = {"value": d["delta"], "tiles": d["median_tiles"], "seed_var": seed_variance(sparse[b]) + seed_variance(a0),
                        "boot": cell_metric(sparse[b], counts[t][keep_all]) - cell_metric(a0, counts[t][keep_all])}
        k = len(terms)
        mean = summarise("delta", float(np.mean([v["value"] for v in terms.values()])),
                         np.mean([v["boot"] for v in terms.values()], axis=0),
                         float(sum(v["seed_var"] for v in terms.values()) / k ** 2), cfg, f"external_curves:{cohort}:{b}:mean")
        rows.append({"cohort": cohort, "task": "mean", "budget": b, "kind": kind, "value": value,
                     "n_patients": min(len(c[0].patients) for c in cells.values()), **mean,
                     "median_tiles": float(np.mean([v["tiles"] for v in terms.values()])),
                     "resamples_kept": int(keep_all.sum()), "resamples_dropped": int((~keep_all).sum())})
    return rows


def tcga_rows(cfg, cells: pd.DataFrame, e_star: pd.DataFrame, tasks: list[str]) -> list[dict]:
    """The A1 cells of the same tasks at e*_t, and their mean Δ and mean median tile count."""
    p, budgets = cfg["analysis"]["primary"], budget_list(cfg)
    star = set(zip(e_star["task"], e_star["encoder"]))
    at_star = np.array([(t, e) in star for t, e in zip(cells["task"], cells["encoder"])], dtype=bool)
    keep = (cells["arm"] == p["arm"]) & (cells["regime"] == p["regime"]) & (cells["split"] == "outer_test") \
        & cells["task"].isin(tasks) & cells["budget"].isin(budgets) & at_star
    c = cells[keep]
    if len(c) != len(tasks) * len(budgets):
        raise ValueError(f"cells.tsv has {len(c)} rows for {len(tasks)} tasks and {len(budgets)} budgets at e*_t")
    rows = []
    for b in budgets:
        kind, value = budget_kind(b)
        at = c[c["budget"] == b]
        for r in at.itertuples():
            rows.append({"cohort": "tcga_brca", "task": r.task, "budget": b, "kind": kind, "value": value,
                         "n_patients": r.n_patients, "delta": r.delta, "delta_low": r.delta_low, "delta_high": r.delta_high,
                         "median_tiles": r.median_tiles, "resamples_kept": r.resamples, "resamples_dropped": 0})
        rows.append({"cohort": "tcga_brca", "task": "mean", "budget": b, "kind": kind, "value": value,
                     "n_patients": int(at["n_patients"].min()), "delta": float(at["delta"].mean()),
                     "delta_low": float("nan"), "delta_high": float("nan"), "median_tiles": float(at["median_tiles"].mean()),
                     "resamples_kept": 0, "resamples_dropped": 0})
    return rows


def table(cfg, finals: list[FinalSpec], e_star: pd.DataFrame, cells: pd.DataFrame, cohort: str) -> pd.DataFrame:
    tasks = list(cfg["analysis"]["external_tasks"][cohort])
    rows = cohort_rows(cfg, finals, e_star, cohort, tasks) + tcga_rows(cfg, cells, e_star, tasks)
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--finals", required=True, help="the run list of the final models (final_models_final.tsv)")
    parser.add_argument("--cells", required=True, help="cells.tsv of aim1.analysis.cells")
    parser.add_argument("--cohort", default="bcnb", help="the external cohort (default: bcnb)")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    result = table(cfg, read_finals(args.finals), pd.read_csv(path, sep="\t"), pd.read_csv(args.cells, sep="\t"), args.cohort)
    out.mkdir(parents=True)
    result.to_csv(out / "external_curves.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "external_curves.tsv", inputs=[path, Path(args.finals), Path(args.cells)], config_path=cfg.path,
                     extra={"step": "external_curves", "cohort": args.cohort, "split": "external"})
    print(result[result["task"] == "mean"].round(4).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
