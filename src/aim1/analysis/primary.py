"""The primary endpoint of each task (main text, Table 2) and the verdict on H1a.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.primary --out $W/analysis/v1/primary

For each trained task, at e*_t with its chosen aggregator (`$W/a0/v1/e_star.tsv`), it reads A0 and
A1 at 10 % of the tiles in the primary regime (`analysis.primary`), with the configuration that the
A0 search selected for each fold, and writes `primary_table.tsv`: A0 with its interval, A1, Δ with
its interval and verdict (`aim1.analysis.delta`), the seed SD of A0 and the flip rate
(`aim1.analysis.flip`). A TCGA-BRCA task also gets Δ of the per-fold means (`delta_pf`, a sensitivity
analysis; Methods, "Statistical analysis"). `--split` gives the split (default `outer_test`).

`h1a.tsv` is the verdict on H1a (Methods, "Endpoints and hypotheses"), for the tissue-wide tasks of
`analysis.h1a`:

- `n_ni`: tasks whose Δ has a lower bound above -δ (the one-sided test at alpha = (1 - ci_level) / 2).
- `n_ni_holm`: the same tasks after the Holm step-down adjustment of the one-sided bootstrap p-values
  (`p_ni`) of the tissue-wide tasks, at the same alpha. A sensitivity analysis.
- `n_ni_margin_sens`: tasks whose lower bound is above -`design_choices.ni_margin_sensitivity`.
- A task without a row counts against H1a (`n_missing`), so the denominator is always the number of
  tissue-wide tasks. The verdict is `holds` if `n_ni` is at least `analysis.h1a.required`, `refuted` if it
  cannot reach it even if every missing task were non-inferior to the margin, and `undetermined` otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import read_cell, resample_counts, run_keys
from aim1.analysis.delta import a0_summary, delta, per_fold_delta
from aim1.analysis.flip import flip_rate
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.runs import best_hp


def primary_cells(cfg, pred_dir, task: str, encoder: str, aggregator: str, folds, a0_seeds, a1_seeds, split: str,
                  hp: str | None = None):
    """The A0 cell and the A1 cell at the primary budget of one task. `hp` forces one configuration for every
    fold (tests on the slice)."""
    a = cfg["analysis"]
    hps = {int(f): hp or best_hp(Path(pred_dir), cfg, task, encoder, aggregator, int(f)) for f in folds}
    classes = cfg["training"]["tasks"][task]["classes"]
    a0 = read_cell(pred_dir, run_keys(task, encoder, aggregator, "A0", "all", "none", hps, a0_seeds), split, classes)
    budget = seed_rule.budget(fraction=float(a["primary"]["fraction"]))
    a1 = read_cell(pred_dir, run_keys(task, encoder, aggregator, a["primary"]["arm"], budget, a["primary"]["regime"],
                                      hps, a1_seeds), split, classes)
    return a0, a1


def primary_row(cfg, pred_dir, task: str, encoder: str, aggregator: str, folds, a0_seeds, a1_seeds, split: str,
                hp: str | None = None) -> dict:
    """Δ, A0 and the flip rate of one task."""
    a0, a1 = primary_cells(cfg, pred_dir, task, encoder, aggregator, folds, a0_seeds, a1_seeds, split, hp)
    counts = resample_counts(a0, int(cfg["analysis"]["bootstrap_resamples"]))
    per_fold = per_fold_delta(a0, a1, cfg, counts) if a0.cohorts == ("tcga_brca",) and a0.folds is not None else {}
    return {"task": task, "encoder": encoder, "aggregator": aggregator, "split": split, **a0_summary(a0, cfg, counts),
            **delta(a0, a1, cfg, counts), **per_fold, **flip_rate(a0, a1, cfg, "a0", counts)}


def holm_reject(p: np.ndarray, alpha: float) -> np.ndarray:
    """Holm's step-down procedure: reject the smallest p-values in order while p_(i) <= alpha / (m - i)."""
    p = np.asarray(p, dtype=float)
    m, reject = len(p), np.zeros(len(p), dtype=bool)
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


def h1a(table: pd.DataFrame, cfg) -> dict:
    """The H1a counts of the tissue-wide tasks. A missing task has p = 1 and no lower bound."""
    c = cfg["analysis"]["h1a"]
    tasks = list(c["tissue_wide"])
    alpha = (1 - float(cfg["analysis"]["ci_level"])) / 2
    margin, sens = float(cfg["design_choices"]["ni_margin"]), float(cfg["design_choices"]["ni_margin_sensitivity"])
    if table["task"].duplicated().any():
        raise ValueError(f"H1a needs one row for each task; twice: {sorted(table['task'][table['task'].duplicated()])}")
    rows = table.set_index("task").reindex(tasks)
    missing = rows["delta"].isna().to_numpy()
    low, p = rows["delta_low"].to_numpy(float), rows["p_ni"].fillna(1.0).to_numpy(float)
    ni = np.where(missing, False, low > -margin)
    n_ni, n_missing, required = int(ni.sum()), int(missing.sum()), int(c["required"])
    verdict = "holds" if n_ni >= required else ("undetermined" if n_ni + n_missing >= required else "refuted")
    return {"n_tasks": len(tasks), "n_missing": n_missing, "required": required, "n_ni": n_ni,
            "n_ni_holm": int(holm_reject(p, alpha)[~missing].sum()),
            "n_ni_margin_sens": int(np.where(missing, False, low > -sens).sum()), "margin": margin,
            "margin_sens": sens, "alpha": alpha, "verdict": verdict,
            "non_inferior": ";".join(t for t, k in zip(tasks, ni) if k),
            "missing": ";".join(t for t, k in zip(tasks, missing) if k)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv")
    parser.add_argument("--split", default="outer_test")
    parser.add_argument("--tasks", nargs="+", help="default: every trained task of the e*_t table")
    parser.add_argument("--folds", nargs="+", default=["all"])
    parser.add_argument("--a0-seeds", nargs="+", type=int, help="default: seeds.training_seeds.a0")
    parser.add_argument("--a1-seeds", nargs="+", type=int, help="default: seeds.training_seeds.tier1")
    parser.add_argument("--hp", help="one configuration for every fold; only for tests on the slice")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    e_star = pd.read_csv(path, sep="\t")
    e_star = e_star[e_star["aggregator"] != "none"]
    if args.tasks:
        e_star = e_star[e_star["task"].isin(args.tasks)]
    a0_seeds = args.a0_seeds or list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a1_seeds = args.a1_seeds or list(range(int(cfg["seeds"]["training_seeds"]["tier1"])))
    rows = []
    for r in e_star.itertuples():
        folds = (range(n_folds(cfg, cfg["training"]["tasks"][r.task]["cohorts"])) if args.folds == ["all"]
                 else [int(f) for f in args.folds])
        rows.append(primary_row(cfg, cfg.output("predictions"), r.task, r.encoder, r.aggregator, folds, a0_seeds,
                                a1_seeds, args.split, args.hp))
    table = pd.DataFrame(rows)
    verdict = pd.DataFrame([h1a(table, cfg)])
    out.mkdir(parents=True)
    for name, frame in {"primary_table.tsv": table, "h1a.tsv": verdict}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=[path], config_path=cfg.path,
                         extra={"step": "primary", "split": args.split, "a0_seeds": a0_seeds, "a1_seeds": a1_seeds})
    print(table[["task", "encoder", "aggregator", "m_a0", "m_sparse", "delta", "delta_low", "delta_high", "ni",
                 "flip_rate"]].round(4).to_string(index=False))
    print(verdict.T.to_string(header=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
