"""Δ of the retrieval tasks R1 and R2 at the primary endpoint, and H1a with them
(main text, Table 2; Methods, "Endpoints and hypotheses").

Run from the root of the repository, after `source configs/env.sh`, after `aim1.analysis.primary`:

    uv run python -m aim1.analysis.retrieval_delta --primary $W/analysis/v1/primary/primary_table.tsv \\
        --out $W/analysis/v1/retrieval_delta

For R1 and R2 (`analysis.retrieval`: the bags, folds and labels of T1 and T5) at e*_t (`e_star.tsv`),
each outer fold is retrieved: the query bags are the labelled bags of the outer test fold, and the
database is the labelled bags of the other folds. The label of a query is that of the database bag with
the highest cosine similarity (`aim1.analysis.retrieval.cosine_top1`). A0 embeds
a bag as the mean of all its tiles; the primary arm (`analysis.primary`, A1 at 10 %) as the mean of the
tiles of a stored test draw, for the query and the database bags alike, one retrieval for each
draw. No model is fitted, so there are no training seeds.

The metric is the macro-F1 over the classes of the task, calculated for each draw and then averaged.
Δ = M(A1) - M(A0). The interval is the paired bootstrap over the query patients, with the
resamples of `aim1.analysis.bootstrap` for these patients (the same as T1 and T5 on the same split),
so a resample weights each query and keeps its neighbour; non-inferior if the lower bound is above -δ.
There is no seed term, because retrieval has no training seeds. The flip rate is the share
of queries whose top-1 label under A1 differs from that under A0, averaged over the draws.

`retrieval_table.tsv` has one row for each retrieval task, with the columns of the primary table that
apply. `h1a.tsv` counts H1a again (`aim1.analysis.primary.h1a`) over the primary table and these rows.
The raw result of every query and draw is in `<task>__<encoder>__<split>.parquet`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import interval, resample_counts
from aim1.analysis.primary import h1a
from aim1.analysis.retrieval import bag_means, cosine_top1
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import TaskBag, embed, grid_of, load_task, n_folds, stored_draws, task_splits


def weighted_macro_f1(y: np.ndarray, p: np.ndarray, w, n_classes: int) -> np.ndarray:
    """(B,): the macro-F1 of each weight row; a class with no true and no predicted query has F1 = 0."""
    w = np.atleast_2d(np.asarray(w, dtype=float))
    f1 = []
    for c in range(n_classes):
        tp, fp, fn = (w @ ((y == c) & (p == c)), w @ ((y != c) & (p == c)), w @ ((y == c) & (p != c)))
        denom = 2 * tp + fp + fn
        f1.append(np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0))
    return np.mean(f1, axis=0)


def sparse_means(features: dict[str, np.ndarray], bags: list[TaskBag], stored: dict, draw: int) -> np.ndarray:
    """(B, d): the mean embedding of the tiles of each bag's stored draw."""
    return np.stack([embed(features, b, stored[(b.name, draw)]).astype(np.float64).mean(axis=0) for b in bags])


def query_rows(bags: list[TaskBag], means: np.ndarray, folds: int) -> pd.DataFrame:
    """The top-1 retrieval of each outer fold: labelled test bags against the labelled bags of the other folds."""
    position = {id(b): i for i, b in enumerate(bags)}
    frames = []
    for fold in range(folds):
        split = task_splits(sorted(bags, key=lambda b: b.name), fold, folds)
        query = [b for b in split["outer_test"] if b.y is not None]
        database = split["train"] + split["inner_val"]
        top, sim = cosine_top1(means[[position[id(b)] for b in query]], means[[position[id(b)] for b in database]])
        frames.append(pd.DataFrame({"outer_fold": fold, "patient_id": [b.name for b in query],
                                    "y_true": [b.y for b in query], "y_pred": [database[t].y for t in top],
                                    "neighbor_id": [database[t].name for t in top], "neighbor_similarity": sim,
                                    "n_database": len(database)}))
    return pd.concat(frames, ignore_index=True).sort_values("patient_id", ignore_index=True)


def retrieval_delta(raw: pd.DataFrame, n_classes: int, cohorts, split: str, cfg) -> dict:
    """Δ, its interval and verdict, and the flip rate, from the raw queries of A0 (draw 0) and the sparse draws."""
    a = cfg["analysis"]
    margin = float(cfg["design_choices"]["ni_margin"])
    a0 = raw[raw["arm"] == "A0"].sort_values("patient_id", ignore_index=True)
    sparse = raw[raw["arm"] != "A0"]
    draws = sorted(sparse["draw"].unique())
    by_draw = [sparse[sparse["draw"] == d].sort_values("patient_id", ignore_index=True) for d in draws]
    for f in by_draw:
        if not f["patient_id"].equals(a0["patient_id"]):
            raise ValueError("the sparse draws do not have the queries of A0")
    y = a0["y_true"].to_numpy(int)
    patients = a0["patient_id"].to_numpy()
    counts = resample_counts(SimpleNamespace(cohorts=tuple(sorted(cohorts)), split=split, patients=patients),
                             int(a["bootstrap_resamples"]))
    ones = np.ones(len(y))
    p0 = a0["y_pred"].to_numpy(int)
    m0, boot0 = weighted_macro_f1(y, p0, ones, n_classes)[0], weighted_macro_f1(y, p0, counts, n_classes)
    per_draw = [weighted_macro_f1(y, f["y_pred"].to_numpy(int), ones, n_classes)[0] for f in by_draw]
    boot1 = np.mean([weighted_macro_f1(y, f["y_pred"].to_numpy(int), counts, n_classes) for f in by_draw], axis=0)
    boot = boot1 - boot0
    flips = np.array([f["y_pred"].to_numpy(int) != p0 for f in by_draw], dtype=float)   # (D, Q)
    flip_boot = (counts @ flips.T).mean(axis=1) / counts.sum(axis=1)
    level = float(a["ci_level"])
    (a0_low, a0_high), (low, high), (f_low, f_high) = interval(boot0, level), interval(boot, level), interval(flip_boot, level)
    m1 = float(np.mean(per_draw))
    return {"m_a0": float(m0), "a0_low": a0_low, "a0_high": a0_high, "n_patients": len(y), "m_sparse": m1,
            "delta": m1 - float(m0), "delta_low": low, "delta_high": high, "ni": bool(low > -margin),
            "p_ni": float(np.mean(boot <= -margin)),
            "single_draw_p10": float(np.percentile(np.array(per_draw) - m0, float(a["single_draw_percentile"]))),
            "sparse_units": len(draws), "resamples": len(counts), "margin": margin,
            "flip_rate": float(flips.mean()), "flip_low": f_low, "flip_high": f_high, "flip_threshold": "top1"}


def retrieval_raw(cfg, name: str, encoder: str, bags: list[TaskBag], features: dict, stored: dict, split: str
                  ) -> pd.DataFrame:
    """The raw queries of A0 and of every stored draw of the primary arm for one retrieval task."""
    label_task = cfg["analysis"]["retrieval"][name]["labels"]
    folds = n_folds(cfg, cfg["training"]["tasks"][label_task]["cohorts"])
    p = cfg["analysis"]["primary"]
    budget = seed_rule.budget(fraction=float(p["fraction"]))
    frames = [query_rows(bags, bag_means(features, bags), folds).assign(arm="A0", budget="all", draw=0)]
    for d in sorted({d for _, d in stored}):
        frames.append(query_rows(bags, sparse_means(features, bags, stored, d), folds).assign(
            arm=p["arm"], budget=budget, draw=d))
    return pd.concat(frames, ignore_index=True).assign(task=name, encoder=encoder, grid=grid_of(cfg, encoder),
                                                       split=split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", required=True, help="primary_table.tsv of aim1.analysis.primary (the same split)")
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--split", default="outer_test", choices=["outer_test"])
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    star_path = cfg.output("a0") / "e_star.tsv"
    e_star = pd.read_csv(star_path, sep="\t").set_index("task")
    primary = pd.read_csv(args.primary, sep="\t")
    if set(primary["split"]) != {args.split}:
        raise ValueError(f"the primary table is not of the split {args.split}")
    p = cfg["analysis"]["primary"]
    budget = seed_rule.budget(fraction=float(p["fraction"]))
    out.mkdir(parents=True)
    rows, inputs = [], [star_path, Path(args.primary)]
    for name, spec in cfg["analysis"]["retrieval"].items():
        encoder = e_star.loc[name, "encoder"]
        task = cfg["training"]["tasks"][spec["labels"]]
        bags, features = load_task(cfg, spec["labels"], encoder)
        grid = grid_of(cfg, encoder)
        stored = {}
        for cohort in task["cohorts"]:
            path = cfg.output("bags") / cohort / grid / p["arm"] / f"{budget}.parquet"
            stored.update({(n, d): idx for (n, d), idx in stored_draws(path, [b for b in bags if b.cohort == cohort]).items()})
            inputs.append(path)
        raw = retrieval_raw(cfg, name, encoder, bags, features, stored, args.split)
        raw_path = out / f"{name}__{encoder}__{args.split}.parquet"
        raw.to_parquet(raw_path, index=False)
        rows.append({"task": name, "encoder": encoder, "aggregator": "none", "split": args.split,
                     **retrieval_delta(raw, len(task["classes"]), task["cohorts"], args.split, cfg)})
        print(f"{name} {encoder}: macro-F1 A0 {rows[-1]['m_a0']:.3f}, A1 {rows[-1]['m_sparse']:.3f}, "
              f"delta {rows[-1]['delta']:.4f} [{rows[-1]['delta_low']:.4f}, {rows[-1]['delta_high']:.4f}]", flush=True)
    table = pd.DataFrame(rows)
    verdict = pd.DataFrame([h1a(pd.concat([primary, table], ignore_index=True), cfg)])
    extra = {"step": "retrieval_delta", "split": args.split, "budget": budget}
    for path, frame in {out / "retrieval_table.tsv": table, out / "h1a.tsv": verdict}.items():
        frame.to_csv(path, sep="\t", index=False, float_format="%.6g")
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
    for raw_path in sorted(out.glob("*.parquet")):
        write_provenance(raw_path, inputs=inputs, config_path=cfg.path, extra=extra)
    print(verdict.T.to_string(header=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
