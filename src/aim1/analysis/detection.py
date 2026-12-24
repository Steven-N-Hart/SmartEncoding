"""Detection of the CAMELYON lesions by the exhaustive and the sparse pipelines (main text, "Lesion size
sets the budget for focal tasks"; Fig. 4b and 4c; Supplementary Table 7; the input table of H1b).

Run from the root of the repository, after `source configs/env.sh` and after `aim1.analysis.lesion_hits`:

    uv run python -m aim1.analysis.detection --hits $W/analysis/v1/lesion_hits/slide_hits.tsv \\
        --out $W/analysis/v1/detection

The task is `lesion_detection.task` (F1) at its e*_t and aggregator (`e_star.tsv`), with the configuration
that the A0 search selected for each fold, on the outer-test predictions. The grid is the grid of that
encoder (G112 for Virchow2). The slides are the positive CAMELYON slides with exhaustive
contours (`camelyon_lesions_v2.tsv`).

- A0 at seed s detects a slide if its score of the positive class is at least the threshold of its
  model (`threshold_val`, Youden's index on the inner-validation bags). A slide is
  A0-detected if A0 detects it at more than `lesion_detection.a0_majority` of its seeds.
- A sparse decision at seed s and draw d detects the slide if its score is at least the A0 threshold
  of seed s (the rule of the flip rate). The seeds of a sparse cell are those of `aim1.analysis.cells`.
- The retention of a slide is the share of the arm's decisions (seeds and draws) that detect it. The
  retention of a stratum or bin is the mean over its A0-detected slides, with the Wilson interval of the
  pooled decisions; the hit and the floor are those of `aim1.analysis.lesion_hits` for the same slides, grid,
  arm and budget, with the Wilson interval of the pooled draws (`lesion_hits.summarize`).

Outputs, in a new directory:

- slide_detection.tsv: one row for each positive slide, arm and budget: the A0 detections and seeds,
  `a0_detected`, the arm's decisions, detections and retention, and the hit, floor, N and L of
  `aim1.analysis.lesion_hits`.
- by_stratum.tsv: for each arm, budget and size stratum, the A0-detected slides, median L, floor, hit and
  retention (Fig. 4b, Supplementary Table 7).
- by_L_tertile.tsv: the arms at `analysis.lesion_hits.table_fraction`, by tertile of N and bin of L
  (`analysis.lesion_hits.l_edges`) (Fig. 4c).
- h1b_input.tsv: one row for each A0-detected slide, fraction budget, seed and draw of `h1b_arm`, with the
  columns of `h1b_glmer.R` (slide_id, detected, lesion_area in mm2, fraction, n_tiles = N on the grid).
- missing.tsv: the arms and budgets without predictions, so that a partial store gives partial tables.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import Cell, read_cell, run_keys
from aim1.analysis.cells import sparse_seeds
from aim1.analysis.lesion_hits import l_bin, summarize
from aim1.annotations.camelyon import LESION_TABLE
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import grid_of, n_folds
from aim1.train.runs import best_hp

POSITIVE = 1
TERTILES = ["small", "medium", "large"]


def decisions(cell: Cell, a0_thresholds: dict[int, np.ndarray]) -> np.ndarray:
    """(U, P) the decision of each unit (seed, draw) of a cell at the A0 threshold of its seed."""
    thr = np.stack([a0_thresholds[s] for s, _ in cell.units])
    return cell.scores[:, :, POSITIVE] >= thr


def a0_thresholds(a0: Cell) -> dict[int, np.ndarray]:
    """The threshold of the A0 model of each seed for each patient (its fold's model)."""
    if any(d != 0 for _, d in a0.units):
        raise ValueError("A0 has one draw")
    return {s: a0.thresholds[i] for i, (s, _) in enumerate(a0.units)}


def a0_detected(a0: Cell, majority: float) -> tuple[np.ndarray, np.ndarray]:
    """The A0 detections of each patient (over seeds) and whether it is A0-detected."""
    hits = (a0.scores[:, :, POSITIVE] >= a0.thresholds).sum(axis=0)
    return hits, hits > majority * len(a0.units)


def slide_rows(a0: Cell, sparse: Cell, lesions: pd.DataFrame, majority: float) -> pd.DataFrame:
    """One row for each positive slide of `lesions` (index slide): A0 and the arm's detections."""
    if not np.array_equal(a0.patients, sparse.patients):
        raise ValueError("the sparse cell does not have the patients of A0")
    if not set(sparse.seeds) <= set(a0.seeds):
        raise ValueError(f"the sparse seeds {sparse.seeds} are not A0 seeds {a0.seeds}")
    pos = {p: i for i, p in enumerate(a0.patients)}
    missing = sorted(set(lesions.index) - set(pos))
    if missing:
        raise ValueError(f"{len(missing)} slides with contours have no prediction, for example {missing[0]}")
    idx = np.array([pos[s] for s in lesions.index])
    if (a0.y[idx] != POSITIVE).any():
        raise ValueError("a slide with lesion contours is not positive")
    hits0, detected0 = a0_detected(a0, majority)
    d = decisions(sparse, a0_thresholds(a0))[:, idx]
    return pd.DataFrame({"slide": lesions.index, "a0_seeds": len(a0.units), "a0_detections": hits0[idx],
                         "a0_detected": detected0[idx], "decisions": d.shape[0], "detections": d.sum(axis=0),
                         "retention": d.mean(axis=0)})


def h1b_rows(a0: Cell, sparse: Cell, lesions: pd.DataFrame, majority: float, fraction: float, grid: str) -> pd.DataFrame:
    """The rows of the H1b model for one fraction budget: each A0-detected slide, seed and draw."""
    pos = {p: i for i, p in enumerate(a0.patients)}
    _, detected0 = a0_detected(a0, majority)
    keep = [s for s in lesions.index if detected0[pos[s]]]
    idx = np.array([pos[s] for s in keep], dtype=int)
    d = decisions(sparse, a0_thresholds(a0))[:, idx]
    units = pd.DataFrame(sparse.units, columns=["seed", "draw"])
    rows = pd.DataFrame({"slide_id": np.tile(keep, len(units)), "detected": d.reshape(-1).astype(int),
                         "seed": np.repeat(units["seed"].to_numpy(), len(keep)),
                         "draw": np.repeat(units["draw"].to_numpy(), len(keep))})
    info = lesions.loc[rows["slide_id"]]
    return rows.assign(lesion_area=info["lesion_area_mm2"].to_numpy(), fraction=fraction,
                       n_tiles=info[f"N_{grid}"].to_numpy().astype(int))


def summaries(table: pd.DataFrame, by: list[str], ci_level: float) -> pd.DataFrame:
    """The hit and the retention of the A0-detected slides of each group."""
    t = table[table["a0_detected"]]
    hit = summarize(t, by, ci_level)
    ret = summarize(t.assign(hits=t["detections"], draws=t["decisions"], hit_rate=t["retention"]), by, ci_level)
    ret = ret.rename(columns={"hit": "retention", "hit_low": "retention_low", "hit_high": "retention_high"})
    return hit.merge(ret[by + ["retention", "retention_low", "retention_high"]], on=by)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hits", required=True, help="slide_hits.tsv of aim1.analysis.lesion_hits")
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    c, lh = cfg["lesion_detection"], cfg["analysis"]["lesion_hits"]
    ci, majority, task = float(cfg["analysis"]["ci_level"]), float(c["a0_majority"]), c["task"]
    star_path = cfg.output("a0") / "e_star.tsv"
    e_star = pd.read_csv(star_path, sep="\t")
    encoder, agg = e_star.set_index("task").loc[task, ["encoder", "aggregator"]]
    grid = grid_of(cfg, encoder)
    lesions_path = cfg.output("annotations") / LESION_TABLE
    lesions = pd.read_csv(lesions_path, sep="\t")
    lesions = lesions[lesions["exhaustive"] & lesions["cohort"].isin(lh["cohorts"])]
    if lesions["slide"].duplicated().any():
        raise ValueError("a slide name is in two cohorts")
    lesions = lesions.set_index("slide")
    hits = pd.read_csv(args.hits, sep="\t")
    hits = hits[hits["grid"] == grid].set_index(["arm", "budget", "slide"]).sort_index()

    pred = cfg.output("predictions")
    t = cfg["training"]["tasks"][task]
    if len(t["classes"]) != 2:
        raise ValueError(f"{task} is not a binary task")
    hps = {f: best_hp(pred, cfg, task, encoder, agg, f) for f in range(n_folds(cfg, t["cohorts"]))}
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a0 = read_cell(pred, run_keys(task, encoder, agg, "A0", "all", "none", hps, a0_seeds), "outer_test", t["classes"])
    table_budget = seed_rule.budget(fraction=float(lh["table_fraction"]))
    fractions = [seed_rule.budget(fraction=float(f)) for f in cfg["budgets"]["fractions"]]
    cells = [(arm, table_budget) for arm in c["arms"]] + [(c["h1b_arm"], b) for b in fractions if b != table_budget]
    rows, h1b, missing = [], [], []
    for arm, budget in cells:
        seeds = sparse_seeds(cfg, (task, encoder, agg, arm, budget, "primary"), e_star)
        try:
            sparse = read_cell(pred, run_keys(task, encoder, agg, arm, budget, "primary", hps, seeds), "outer_test",
                               t["classes"])
        except FileNotFoundError as e:
            missing.append({"task": task, "encoder": encoder, "arm": arm, "budget": budget, "error": str(e)})
            continue
        s = slide_rows(a0, sparse, lesions, majority)
        h = hits.loc[(arm, budget)].reindex(s["slide"])
        rows.append(s.assign(arm=arm, budget=budget, grid=grid, size_stratum=lesions.loc[s["slide"], "size_stratum"].to_numpy(),
                             N=h["N"].to_numpy(), L=h["L"].to_numpy(), b=h["b"].to_numpy(), draws=h["draws"].to_numpy(),
                             hits=h["hits"].to_numpy(), hit_rate=h["hit_rate"].to_numpy(), floor=h["floor"].to_numpy()))
        if arm == c["h1b_arm"] and budget in fractions:
            h1b.append(h1b_rows(a0, sparse, lesions, majority, float(budget[1:]), grid).assign(budget=budget))
    if not rows:
        raise FileNotFoundError(f"no sparse cell of {task} has predictions: {missing}")
    table = pd.concat(rows, ignore_index=True)
    if table["hit_rate"].isna().any():
        raise ValueError("a slide has no hit in slide_hits.tsv on the grid")
    by_stratum = summaries(table, ["arm", "budget", "size_stratum"], ci)
    at_table = table[(table["budget"] == table_budget) & table["a0_detected"]].copy()
    n_slide = at_table.drop_duplicates("slide").set_index("slide")["N"]
    by_l = pd.DataFrame()
    if len(n_slide) >= 3:
        at_table["n_tertile"] = at_table["slide"].map(pd.qcut(n_slide, 3, labels=TERTILES)).astype(str)
        at_table["l_bin"] = l_bin(at_table["L"], lh["l_edges"])
        by_l = summaries(at_table, ["arm", "budget", "n_tertile", "l_bin"], ci)
    out.mkdir(parents=True)
    inputs = [star_path, lesions_path, Path(args.hits)]
    extra = {"step": "detection", "task": task, "encoder": encoder, "aggregator": agg, "grid": grid, "hp": hps,
             "a0_majority": majority, "a0_detected": int(table.drop_duplicates("slide")["a0_detected"].sum()),
             "slides": int(len(lesions)), "tertile_edges": [float(x) for x in n_slide.quantile([1 / 3, 2 / 3])]}
    frames = {"slide_detection.tsv": table, "by_stratum.tsv": by_stratum, "by_L_tertile.tsv": by_l,
              "h1b_input.tsv": pd.concat(h1b, ignore_index=True) if h1b else pd.DataFrame(),
              "missing.tsv": pd.DataFrame(missing)}
    for name, frame in frames.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=inputs, config_path=cfg.path, extra=extra)
    print(f"{task} {encoder} {agg} on {grid}: {extra['a0_detected']} of {len(lesions)} slides A0-detected")
    print(by_stratum[by_stratum["budget"] == table_budget].round(3).to_string(index=False))
    print(f"{len(missing)} cells miss predictions; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
