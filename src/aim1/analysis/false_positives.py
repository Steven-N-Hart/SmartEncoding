"""The false-positive rate of the sparse pipelines on negative CAMELYON slides, and detection split by whether a
draw sampled a lesion tile (main text, "Lesion size sets the budget for focal tasks").

Detection retention (`aim1.analysis.detection`) can exceed the hit rate for lesions under 1 mm: a slide can be called
positive although the draw has no lesion tile. A sparse bag of normal tiles can also cross the A0 threshold on its own,
so this file measures that rate and compares it with the detections of the draws that have no lesion tile.

Run from the root of the repository, after `source configs/env.sh` and after `aim1.analysis.lesion_hits`:

    uv run python -m aim1.analysis.false_positives --out $W/analysis/v1/false_positives

The task, encoder, aggregator, grid, A0 model and thresholds, A0-detected slides and the sparse cells are those of
`aim1.analysis.detection` (`lesion_detection`; F1 at e*_t). A sparse decision at seed s and draw d is positive if
its score is at least the A0 threshold of seed s.

- The false-positive rate of an arm and budget is the share of its decisions that are positive on the negative
  slides of the task (all labelled negative slides, not only those with contours), with the Wilson interval of the
  pooled decisions (`analysis.ci_level`). It is also given for each tertile of N (tissue tiles of the slide on the
  grid; the tertiles are of the negative slides). The A0 row is the rate of A0 itself at its own thresholds.
- Detection by hit: for the A0-detected slides, the decisions are split by whether the draw of the decision selected
  one or more tiles whose center is in a lesion (the rule of `aim1.analysis.lesion_hits`, from the bag index store). Each size stratum, and
  all strata, give the share of positive decisions among the draws with a hit and among the draws without one.

Outputs, in a new directory: false_positive_rate.tsv, detection_by_hit.tsv, slide_by_hit.tsv (the same split for each
A0-detected slide, so that a few slides can be seen to carry a stratum) and missing.tsv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import read_cell, run_keys
from aim1.analysis.cells import sparse_seeds
from aim1.analysis.detection import POSITIVE, a0_detected, a0_thresholds, decisions
from aim1.analysis.lesion_hits import SHIFT, strata_order
from aim1.analysis.tertiles import tertile_labels
from aim1.annotations.camelyon import LESION_TABLE
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import grid_of, n_folds
from aim1.train.runs import best_hp

NEGATIVE = 0


def rate(k: int, n: int, ci_level: float) -> dict:
    """The share k of n, with its Wilson interval."""
    low, high = binomtest(int(k), int(n)).proportion_ci(confidence_level=ci_level, method="wilson")
    return {"positive": int(k), "decisions": int(n), "rate": k / n, "low": low, "high": high}


def false_positive_rows(d: np.ndarray, group: np.ndarray, ci_level: float) -> pd.DataFrame:
    """One row for `all` and one for each value of `group` (P,): the positive share of the decisions d (U, P)."""
    rows = []
    for name, keep in [("all", np.ones(d.shape[1], dtype=bool))] + [(g, group == g) for g in sorted(set(group))]:
        part = d[:, keep]
        rows.append({"group": name, "slides": int(keep.sum()), **rate(part.sum(), part.size, ci_level)})
    return pd.DataFrame(rows)


def draw_hits(selected: pd.DataFrame, lesion_tiles: pd.DataFrame, slides: list[str]) -> pd.DataFrame:
    """(slide, draw) -> whether the draw selected a tile in a lesion, for the `slides` (rows, the draws in columns).
    `selected` has the bag-store columns bag, draw, slide and row; `lesion_tiles` has slide and row."""
    code = {s: i for i, s in enumerate(slides)}
    tile = lambda f: f["slide"].map(code).to_numpy(np.int64) * SHIFT + f["row"].to_numpy(np.int64)
    known = lesion_tiles[lesion_tiles["slide"].isin(code)]
    hit = pd.Series(np.isin(tile(selected), tile(known))).groupby(
        [selected["slide"].to_numpy(), selected["draw"].to_numpy()]).any()
    table = hit.unstack(level=1).reindex(slides)
    if table.isna().any().any():
        raise ValueError("a slide has no tiles for a draw")
    return table.astype(bool)


def by_hit_rows(d: np.ndarray, hit: np.ndarray, stratum: np.ndarray, order: list[str], ci_level: float) -> pd.DataFrame:
    """Detection of d (U, S) among the decisions with and without a lesion tile in the draw (hit, (U, S)), for all
    strata and for each stratum of `stratum` (S,)."""
    rows = []
    for name, keep in [("all", np.ones(d.shape[1], dtype=bool))] + [(s, stratum == s) for s in order]:
        for h in (True, False):
            m = hit[:, keep] == h
            n = int(m.sum())
            if n == 0:
                continue
            slides = int(m.any(axis=0).sum())
            rows.append({"size_stratum": name, "hit": h, "slides": slides, **rate(d[:, keep][m].sum(), n, ci_level)})
    return pd.DataFrame(rows)


def slide_by_hit_rows(d: np.ndarray, hit: np.ndarray, slides: list[str]) -> pd.DataFrame:
    """One row for each slide and hit status with decisions: the decisions of d (U, S) and the positive ones."""
    rows = []
    for j, slide in enumerate(slides):
        for h in (True, False):
            m = hit[:, j] == h
            if m.any():
                rows.append({"slide": slide, "hit": h, "decisions": int(m.sum()), "positive": int(d[m, j].sum())})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    c, lh = cfg["lesion_detection"], cfg["analysis"]["lesion_hits"]
    ci, majority, task = float(cfg["analysis"]["ci_level"]), float(c["a0_majority"]), c["task"]
    star_path = cfg.output("a0") / "e_star.tsv"
    encoder, agg = pd.read_csv(star_path, sep="\t").set_index("task").loc[task, ["encoder", "aggregator"]]
    grid = grid_of(cfg, encoder)
    lesions_path = cfg.output("annotations") / LESION_TABLE
    labels_path = cfg.output("annotations") / "camelyon_tile_labels.parquet"
    lesions = pd.read_csv(lesions_path, sep="\t")
    lesions = lesions[lesions["exhaustive"] & lesions["cohort"].isin(lh["cohorts"])]
    if lesions["slide"].duplicated().any():
        raise ValueError("a slide name is in two cohorts")
    lesions = lesions.set_index("slide")
    labels = pd.read_parquet(labels_path)
    labels = labels[(labels["grid"] == grid) & (labels["label"] == "tumor")]
    counts = labels.groupby("slide").size().reindex(lesions.index, fill_value=0)
    if (counts != lesions[f"L_{grid}"]).any():
        raise ValueError(f"the lesion tiles of {int((counts != lesions[f'L_{grid}']).sum())} slides differ from the labels")
    lesion_tiles = labels.rename(columns={"tile_index": "row"})[["slide", "row"]]

    pred = cfg.output("predictions")
    t = cfg["training"]["tasks"][task]
    hps = {f: best_hp(pred, cfg, task, encoder, agg, f) for f in range(n_folds(cfg, t["cohorts"]))}
    a0_seeds = list(range(int(cfg["seeds"]["training_seeds"]["a0"])))
    a0 = read_cell(pred, run_keys(task, encoder, agg, "A0", "all", "none", hps, a0_seeds), "outer_test", t["classes"])
    pos = {p: i for i, p in enumerate(a0.patients)}
    thr = a0_thresholds(a0)
    neg = np.flatnonzero(a0.y == NEGATIVE)
    n_tiles = a0.n_tiles[0, neg]
    tertile = tertile_labels(n_tiles)
    _, detected0 = a0_detected(a0, majority)
    keep = [s for s in lesions.index if detected0[pos[s]]]
    idx = np.array([pos[s] for s in keep], dtype=int)
    if not np.array_equal(a0.n_tiles[0, idx], lesions.loc[keep, f"N_{grid}"].to_numpy()):
        raise ValueError("N of A0 differs from N of the lesion table")
    stratum = lesions.loc[keep, "size_stratum"].to_numpy()
    order = [s for s in strata_order(lesions) if s in set(stratum)]

    own = (a0.scores[:, :, POSITIVE] >= a0.thresholds)[:, neg]
    fp = [false_positive_rows(own, tertile, ci).assign(arm="A0", budget="all")]
    table_budget = seed_rule.budget(fraction=float(lh["table_fraction"]))
    fractions = [seed_rule.budget(fraction=float(f)) for f in cfg["budgets"]["fractions"]]
    cells = [(arm, table_budget) for arm in c["arms"]] + [(c["h1b_arm"], b) for b in fractions if b != table_budget]
    cohort_of = lesions.loc[keep, "cohort"]
    by_hit, by_slide, missing = [], [], []
    for arm, budget in cells:
        seeds = sparse_seeds(cfg, (task, encoder, agg, arm, budget, "primary"), pd.read_csv(star_path, sep="\t"))
        try:
            sparse = read_cell(pred, run_keys(task, encoder, agg, arm, budget, "primary", hps, seeds), "outer_test",
                               t["classes"])
        except FileNotFoundError as e:
            missing.append({"task": task, "encoder": encoder, "arm": arm, "budget": budget, "error": str(e)})
            continue
        if not np.array_equal(a0.patients, sparse.patients):
            raise ValueError("the sparse cell does not have the patients of A0")
        d = decisions(sparse, thr)
        fp.append(false_positive_rows(d[:, neg], tertile, ci).assign(arm=arm, budget=budget))
        draws = {}
        for cohort in sorted(set(cohort_of)):
            slides = [s for s in keep if cohort_of[s] == cohort]
            chosen = pq.read_table(cfg.output("bags") / cohort / grid / arm / f"{budget}.parquet",
                                   filters=[("slide", "in", slides)]).to_pandas()
            draws.update(draw_hits(chosen, lesion_tiles, slides).T.to_dict("series"))
        draw_of = [dr for _, dr in sparse.units]
        hit = np.stack([[bool(draws[s][dr]) for s in keep] for dr in draw_of])
        by_hit.append(by_hit_rows(d[:, idx], hit, stratum, order, ci).assign(arm=arm, budget=budget))
        by_slide.append(slide_by_hit_rows(d[:, idx], hit, keep).assign(arm=arm, budget=budget))
    fp_table = pd.concat(fp, ignore_index=True)[["arm", "budget", "group", "slides", "positive", "decisions", "rate", "low", "high"]]
    hit_table = (pd.concat(by_hit, ignore_index=True) if by_hit else pd.DataFrame())
    out.mkdir(parents=True)
    inputs = [star_path, lesions_path, labels_path]
    extra = {"step": "false_positives", "task": task, "encoder": encoder, "aggregator": agg, "grid": grid, "hp": hps,
             "a0_majority": majority, "negative_slides": int(len(neg)), "a0_detected_slides": len(keep)}
    for name, frame in {"false_positive_rate.tsv": fp_table, "detection_by_hit.tsv": hit_table,
                        "slide_by_hit.tsv": pd.concat(by_slide, ignore_index=True) if by_slide else pd.DataFrame(),
                        "missing.tsv": pd.DataFrame(missing)}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=inputs, config_path=cfg.path, extra=extra)
    print(f"{task} {encoder} {agg} on {grid}: {len(neg)} negative slides, {len(keep)} A0-detected positive slides")
    show = fp_table[(fp_table["group"] == "all") & fp_table["budget"].isin([table_budget, "all"])]
    print(show.round(3).to_string(index=False))
    print(f"{len(missing)} cells miss predictions; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
