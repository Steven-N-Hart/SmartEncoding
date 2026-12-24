"""The fit T(phi) = T_fixed + phi * T_var of each pipeline, and its residual check.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.timing_fit --runs $W/timing/raw/sweep_runs.tsv --out $W/analysis/v1/timing_fit

`--runs` is a table with one row for each timed run: `pipeline`, `slide_id`, `budget` (the
fraction phi of the tiles, in (0, 1]; a row with no fraction, for a count budget, is not used),
`repeat` and `seconds` (the time from opening the slide file to the slide-level output). The run
script `aim1.timing.run_timing` writes it. Only the slides of the sweep subset (`sweep_subset` in the
timing set of `aim1.timing.select_timing_set`) are used, and every pipeline must have every sweep slide
at every budget that it has.

For each pipeline and budget, the time is the median over the slides of the mean time over the
repeats of a slide. The fit minimizes the squared relative error, so the large budgets do not
decide the fit alone: the rows of the least squares problem are divided by the time. T_fixed is the
time at no tiles, T_var is the extra time of all the tiles, and T(1) / T_fixed = 1 + T_var / T_fixed
is the limit of the speedup T(1) / T(phi) as phi goes to 0. The relative residual at a measured
budget is (T - fit) / fit. If its absolute value is more than `analysis.timing.residual_limit` at any
budget, `holds` is false and the script prints the pipeline: the linear model does not hold for it.
With two budgets the line goes through both points, so the residuals are 0 and say nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

COLUMNS = ["pipeline", "slide_id", "budget", "repeat", "seconds"]


def sweep_runs(runs: pd.DataFrame, sweep_slides) -> pd.DataFrame:
    """The runs of the sweep subset with a fraction budget. Stops if a pipeline lacks a slide at a budget."""
    missing = [c for c in COLUMNS if c not in runs.columns]
    if missing:
        raise ValueError(f"the runs table has no column {missing}")
    sweep = set(sweep_slides)
    runs = runs[runs["budget"].notna() & runs["slide_id"].isin(sweep)]
    if ((runs["budget"] <= 0) | (runs["budget"] > 1)).any():
        raise ValueError("a budget is not a fraction in (0, 1]")
    if runs["seconds"].isna().any() or (runs["seconds"] <= 0).any():
        raise ValueError("a run has no positive time")
    for (pipeline, budget), g in runs.groupby(["pipeline", "budget"]):
        lacking = sweep - set(g["slide_id"])
        if lacking:
            raise ValueError(f"{pipeline} at {budget:g} lacks {len(lacking)} sweep slides, for example {sorted(lacking)[0]}")
    return runs


def budget_times(runs: pd.DataFrame) -> pd.DataFrame:
    """The time of each pipeline and budget: the median over slides of the mean over repeats."""
    per_slide = runs.groupby(["pipeline", "budget", "slide_id"])["seconds"].mean().reset_index()
    out = per_slide.groupby(["pipeline", "budget"])["seconds"].agg(["median", "count"]).reset_index()
    return out.rename(columns={"median": "seconds", "count": "n_slides"})


def fit_line(phi: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """T_fixed and T_var from the least squares of the relative error."""
    design = np.column_stack([np.ones_like(phi), phi]) / t[:, None]
    (fixed, var), *_ = np.linalg.lstsq(design, np.ones_like(t), rcond=None)
    return float(fixed), float(var)


def fit_pipelines(times: pd.DataFrame, limit: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    fits, residuals = [], []
    for pipeline, g in times.groupby("pipeline", sort=True):
        g = g.sort_values("budget")
        if len(g) < 2:
            raise ValueError(f"{pipeline} has one budget; the fit needs two")
        phi, t = g["budget"].to_numpy(float), g["seconds"].to_numpy(float)
        fixed, var = fit_line(phi, t)
        fit = fixed + var * phi
        resid = (t - fit) / fit
        residuals.append(g.assign(fit_seconds=fit, relative_residual=resid))
        fits.append({"pipeline": pipeline, "n_budgets": len(g), "n_slides": int(g["n_slides"].min()),
                     "t_fixed": fixed, "t_var": var, "t_at_1": fixed + var,
                     "max_speedup": (fixed + var) / fixed if fixed > 0 else float("inf"),
                     "max_abs_residual": float(np.abs(resid).max()),
                     "holds": bool(np.abs(resid).max() <= limit) if len(g) > 2 else True,
                     "residual_check": "yes" if len(g) > 2 else "no (two budgets)"})
    return pd.DataFrame(fits), pd.concat(residuals, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="the table of timed runs")
    parser.add_argument("--timing-set", help="default: paths.outputs.timing/timing_set.tsv")
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    set_path = Path(args.timing_set) if args.timing_set else cfg.output("timing") / "timing_set.tsv"
    timing_set = pd.read_csv(set_path, sep="\t")
    sweep = timing_set.loc[timing_set["sweep_subset"].astype(str) == "True", "slide_id"]
    runs = sweep_runs(pd.read_csv(args.runs, sep="\t"), sweep)
    limit = float(cfg["analysis"]["timing"]["residual_limit"])
    fits, residuals = fit_pipelines(budget_times(runs), limit)
    out.mkdir(parents=True)
    for name, table in {"timing_fit.tsv": fits, "timing_residuals.tsv": residuals}.items():
        table.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=[Path(args.runs), set_path], config_path=cfg.path,
                         extra={"step": "timing_fit", "sweep_slides": int(len(set(sweep))), "residual_limit": limit})
    print(fits.round(4).to_string(index=False))
    for r in fits[~fits["holds"]].itertuples():
        print(f"WARNING: the linear model does not hold for {r.pipeline} "
              f"(largest relative residual {r.max_abs_residual:.1%}, limit {limit:.0%})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
