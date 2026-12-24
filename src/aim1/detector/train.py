"""The training sets and fits of the tumor detector (arm A4).

Run from the root of the repository, after `source configs/env.sh`, when the tile labels of
`aim1.annotations` and the packed CTransPath-CHIEF caches (`aim1.features.pack_cache`) exist:

    uv run python -m aim1.detector.train                # every fit
    uv run python -m aim1.detector.train --fits final   # only these fits

Training tiles (grid G256l, CTransPath-CHIEF), from `paths.outputs.annotations`:

- BCSS and TIGER ROI tiles, BCNB tumor tiles of the splits in
  `design_choices.detector_bcnb_training_splits`, and CAMELYON: the lesion tiles of
  every positive slide with outlines are tumor; the other tiles of negative slides and of
  slides with exhaustive outlines are non-tumor. The TIGER WSIBULK tiles are never used.
  Slides that the slide quality control excludes are left out.
- Each slide keeps all its tumor tiles and at most `detector.max_non_tumor_per_slide`
  non-tumor tiles, drawn with the seed rule (the same draw for every fit).
- The fits: `tcga_<k>` leaves out the BCSS and TIGER tiles of the TCGA sites in outer
  fold k; `camelyon_<j>` leaves out the CAMELYON slides of group j; `final` uses all.

Each fit standardizes the embeddings and fits an L2 logistic regression with
balanced class weights: minimize C * sum(w * log loss) + |coef|^2 / 2, with SciPy's L-BFGS
(the scikit-learn objective). C comes from `detector.C_grid` by `detector.cv_folds`-fold
cross-validation grouped by slide, on the class-weighted log loss of the out-of-fold
predictions. The threshold gives a tile sensitivity of `design_choices.detector_sensitivity`
on the out-of-fold tumor predictions at that C. The final model is refit on all
the training tiles of the fit.

Outputs, in `paths.outputs.detector`: fits/<fit>.npz (coef, intercept, mean, scale) and
fits.tsv (C, threshold, cross-validation losses and tile counts), with provenance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from aim1 import seeds
from aim1.annotations.camelyon import LESION_TABLE
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

PACK_COHORTS = {"tcga_brca", "camelyon16", "camelyon17", "bcnb", "tiger"}


def threshold_at_sensitivity(tumor_scores: np.ndarray, sensitivity: float) -> float:
    """The highest threshold t with at least `sensitivity` of the tumor scores >= t."""
    s = np.sort(np.asarray(tumor_scores))
    k = int(np.ceil(np.round(sensitivity * len(s), 9)))
    return float(s[len(s) - k])


def cap_non_tumor(rows: pd.DataFrame, cap: int, rng_for) -> pd.DataFrame:
    """All tumor rows, and at most `cap` non-tumor rows of each slide, drawn with `rng_for(source, slide)`."""
    parts = [rows[rows["y"] == 1]]
    for (source, slide), r in rows[rows["y"] == 0].groupby(["source", "slide"], sort=True):
        r = r.sort_values("tile_index")
        if len(r) > cap:
            r = r.iloc[np.sort(rng_for(source, slide).choice(len(r), size=cap, replace=False))]
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def fit_rows(rows: pd.DataFrame, fit: str, site_fold: dict, bcnb_splits: list[str]) -> pd.DataFrame:
    """The training rows of one fit."""
    keep = (rows["source"] != "bcnb") | rows["split"].isin(bcnb_splits)
    if fit.startswith("tcga_") and fit[5:].isdigit():
        k = int(fit[5:])
        annotated = rows["source"].isin(["bcss", "tiger"])
        keep &= ~(annotated & (rows["site"].map(site_fold) == k))
    elif fit.startswith("camelyon_") and fit[9:].isdigit():
        keep &= ~(rows["source"].str.startswith("camelyon") & (rows["group"] == int(fit[9:])))
    elif fit != "final":
        raise ValueError(f"Unknown detector fit {fit!r}: use tcga_<k>, camelyon_<j> or final")
    return rows[keep]


def _fit_logistic(X: np.ndarray, y: np.ndarray, C: float, max_iter: int = 500) -> tuple[np.ndarray, float]:
    """L2 logistic regression with balanced class weights (scikit-learn's objective), by L-BFGS."""
    w = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), len(y) / (2 * max((1 - y).sum(), 1))).astype(np.float64)
    yf = y.astype(np.float64)

    def loss_grad(p):
        coef, b = p[:-1], p[-1]
        z = (X @ coef.astype(X.dtype)).astype(np.float64) + b
        g = C * w * (expit(z) - yf)
        loss = C * np.sum(w * (np.logaddexp(0.0, z) - yf * z)) + 0.5 * coef @ coef
        return loss, np.r_[(X.T @ g.astype(X.dtype)).astype(np.float64) + coef, g.sum()]

    p = minimize(loss_grad, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": max_iter}).x
    return p[:-1], float(p[-1])


def _weighted_log_loss(y: np.ndarray, prob: np.ndarray) -> float:
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-12), 0.5 / max(1 - y.mean(), 1e-12))
    prob = np.clip(prob, 1e-12, 1 - 1e-12)
    return float(np.sum(w * -(y * np.log(prob) + (1 - y) * np.log(1 - prob))) / np.sum(w))


def group_folds(groups: np.ndarray, y: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """A fold for each row; all rows of a group share it. Groups go, in a seeded order with the
    most tumor first, to the fold with the fewest tumor rows, so the folds have similar tumor counts."""
    names, inverse = np.unique(groups, return_inverse=True)
    tumor = np.bincount(inverse, weights=y, minlength=len(names))
    size = np.bincount(inverse, minlength=len(names))
    order = rng.permutation(len(names))
    order = order[np.lexsort((-size[order], -tumor[order]))]
    fold_of, load = np.empty(len(names), dtype=int), np.zeros((folds, 2))
    for g in order:
        f = int(np.lexsort((load[:, 1], load[:, 0]))[0])
        fold_of[g] = f
        load[f] += (tumor[g], size[g])
    return fold_of[inverse]


def fit_detector(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C_grid: list[float], folds: int,
                 sensitivity: float, seed: int) -> dict:
    """Choose C by grouped cross-validation, set the threshold on the out-of-fold tumor
    predictions, and refit on all rows."""
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int)
    fold = group_folds(groups, y, folds, np.random.default_rng(seed))
    oof = {}
    for C in C_grid:
        prob = np.empty(len(y))
        for f in range(folds):
            train, test = fold != f, fold == f
            mean, scale = X[train].mean(0), X[train].std(0) + 1e-6
            coef, b = _fit_logistic((X[train] - mean) / scale, y[train], C)
            prob[test] = expit(((X[test] - mean) / scale) @ coef.astype(np.float32) + b)
        oof[C] = prob
    losses = {C: _weighted_log_loss(y, oof[C]) for C in C_grid}
    best = min(C_grid, key=lambda C: (losses[C], C))
    threshold = threshold_at_sensitivity(oof[best][y == 1], sensitivity)
    mean, scale = X.mean(0), X.std(0) + 1e-6
    coef, b = _fit_logistic((X - mean) / scale, y, best)

    def predict(Z):
        return expit(((np.asarray(Z, dtype=np.float32) - mean) / scale) @ coef.astype(np.float32) + b)

    return {"C": best, "threshold": threshold, "cv_log_loss": losses, "coef": coef, "intercept": b,
            "mean": mean, "scale": scale, "predict": predict,
            "oof_sensitivity": float((oof[best][y == 1] >= threshold).mean()),
            "oof_specificity": float((oof[best][y == 0] < threshold).mean())}


def annotation_rows(cfg) -> pd.DataFrame:
    """Every labelled G256l tile that a detector fit can use (no WSIBULK), with its pack and group."""
    A, dc = cfg.output("annotations"), cfg["design_choices"]
    cls = {"tumor": 1, "non_tumor": 0}
    parts = []
    for name in ("bcss", "tiger", "bcnb"):
        t = pd.read_parquet(A / f"{name}_tile_labels.parquet")
        parts.append(t.assign(source=name, y=t["label"].map(cls), split=t.get("split"), group=np.nan))
    # CAMELYON: lesion tiles of every positive slide with outlines; the other tiles of negative
    # slides and of slides with exhaustive outlines.
    lesions = pd.read_csv(A / LESION_TABLE, sep="\t")
    lesion_tiles = pd.read_parquet(A / "camelyon_tile_labels.parquet")
    lesion_tiles = lesion_tiles[lesion_tiles["grid"] == "G256l"]
    labels = pd.read_parquet(cfg.output("labels") / "camelyon_labels.parquet")
    folds = pd.read_csv(cfg.repo_path("inputs") / "camelyon_folds.tsv", sep="\t")
    group = dict(zip(zip(folds["cohort"], folds["slide_id"]), folds["outer_fold"]))
    exhaustive = set(zip(lesions.loc[lesions["exhaustive"], "cohort"], lesions.loc[lesions["exhaustive"], "slide"]))
    negative = set(zip(labels.loc[labels["stratum"] == "negative", "cohort"], labels.loc[labels["stratum"] == "negative", "slide_id"]))
    for cohort in ("camelyon16", "camelyon17"):
        index = pd.read_csv(cfg.output("packed") / cohort / "ctranspath_index.tsv", sep="\t", dtype={"slide": str})
        lt = lesion_tiles[lesion_tiles["cohort"] == cohort]
        parts.append(lt.assign(source=cohort, y=1, label="tumor", source_class="lesion", site=None, split=None,
                               group=[group[(cohort, s)] for s in lt["slide"]]))
        in_lesion = lt.groupby("slide")["tile_index"].apply(set).to_dict()
        for r in index.itertuples():
            if (cohort, r.slide) not in exhaustive and (cohort, r.slide) not in negative:
                continue
            tiles = np.setdiff1d(np.arange(r.stop - r.start), list(in_lesion.get(r.slide, ())))
            parts.append(pd.DataFrame({"cohort": cohort, "job_dir": r.job_dir, "slide": r.slide, "tile_index": tiles,
                                       "label": "non_tumor", "source_class": "outside lesion", "site": None,
                                       "split": None, "group": group[(cohort, r.slide)], "source": cohort, "y": 0}))
    rows = pd.concat(parts, ignore_index=True)
    excluded = pd.read_csv(cfg.output("qc") / "excluded_slides_v2.csv", dtype={"slide_id": str})
    excluded = excluded[excluded["status"] == "excluded"]
    dropped = set(zip(excluded["cohort"], excluded["slide_id"]))
    manifest_cohort = rows["source"].replace({"bcss": "tcga_brca"})   # BCSS slides are TCGA-BRCA slides
    rows = rows[[(c, s) not in dropped for c, s in zip(manifest_cohort, rows["slide"].astype(str))]]
    rows["pack"] = [j.split("/")[0] if j.split("/")[0] in PACK_COHORTS else j for j in rows["job_dir"]]
    return rows[["source", "pack", "job_dir", "slide", "tile_index", "y", "site", "split", "group",
                 "source_class"]].reset_index(drop=True)


def embeddings(rows: pd.DataFrame, cfg) -> np.ndarray:
    """The CTransPath-CHIEF embedding of each row: packed caches, or the Trident file of a slide that is not packed."""
    X = np.empty((len(rows), cfg["cache_audit"]["embedding_dim"]["ctranspath"]), dtype=np.float32)
    for pack, r in rows.groupby("pack"):
        if pack in PACK_COHORTS:
            index = pd.read_csv(cfg.output("packed") / pack / "ctranspath_index.tsv", sep="\t", dtype={"slide": str})
            start = dict(zip(zip(index["job_dir"], index["slide"]), index["start"]))
            packed = np.load(cfg.output("packed") / pack / "ctranspath.npy", mmap_mode="r")
            at = np.array([start[(j, s)] for j, s in zip(r["job_dir"], r["slide"].astype(str))]) + r["tile_index"].to_numpy()
            order = np.argsort(at)
            X[r.index.to_numpy()[order]] = packed[at[order]]
        else:   # the annotation-only job, outside the Trident root
            root = Path(cfg["paths"]["work_root"]) / "trident" / pack
            for (job_dir, slide), s in r.groupby(["job_dir", "slide"]):
                with h5py.File(root / "10x_256px_0px_overlap" / "features_ctranspath" / f"{slide}.h5") as f:
                    X[s.index.to_numpy()] = f["features"][:][s["tile_index"].to_numpy()]
    return X


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fits", nargs="+", help="the fits to make (default: tcga_0..4, camelyon_0..6, final)")
    args = parser.parse_args(argv)
    cfg = load_config()
    d, dc = cfg["detector"], cfg["design_choices"]
    tcga_folds = pd.read_csv(cfg.repo_path("inputs") / "tcga_folds.tsv", sep="\t")
    site_fold = dict(zip(tcga_folds["site"], tcga_folds["outer_fold"]))
    camelyon_groups = sorted(pd.read_csv(cfg.repo_path("inputs") / "camelyon_folds.tsv",
                                         sep="\t")["outer_fold"].unique())
    fits = args.fits or [*(f"tcga_{k}" for k in sorted(tcga_folds["outer_fold"].unique())),
                         *(f"camelyon_{j}" for j in camelyon_groups), "final"]
    out_dir = cfg.output("detector")
    table_path = check_output(cfg, out_dir / "fits.tsv")
    model_paths = {f: check_output(cfg, out_dir / "fits" / f"{f}.npz") for f in fits}
    rows = annotation_rows(cfg)
    rows = cap_non_tumor(rows, d["max_non_tumor_per_slide"],
                         lambda source, slide: seeds.rng("detector_non_tumor", cohort=source, bag=str(slide), grid="G256l"))
    X = embeddings(rows, cfg)
    print(f"{len(rows)} training tiles ({int(rows['y'].sum())} tumor) before the fits", flush=True)
    records = []
    (out_dir / "fits").mkdir(parents=True, exist_ok=True)
    for f in fits:
        r = fit_rows(rows, f, site_fold, dc["detector_bcnb_training_splits"])
        groups = (r["source"] + "/" + r["slide"].astype(str)).to_numpy()
        fit = fit_detector(X[r.index.to_numpy()], r["y"].to_numpy(), groups, d["C_grid"], d["cv_folds"],
                           dc["detector_sensitivity"], seeds.seed("detector_cv", arm="A4", bag=f) % 2**32)
        np.savez(model_paths[f], coef=fit["coef"], intercept=fit["intercept"], mean=fit["mean"], scale=fit["scale"])
        records.append({"fit": f, "C": fit["C"], "threshold": fit["threshold"],
                        "oof_sensitivity": fit["oof_sensitivity"], "oof_specificity": fit["oof_specificity"],
                        "tumor_tiles": int(r["y"].sum()), "non_tumor_tiles": int((r["y"] == 0).sum()),
                        "slides": int(len(set(groups))),
                        "tiles_by_source": json.dumps(r.groupby("source")["y"].agg(["sum", "size"]).to_dict("index")),
                        "cv_log_loss": json.dumps({str(c): round(v, 6) for c, v in fit["cv_log_loss"].items()})})
        print(f"{f}: C {fit['C']:g}, threshold {fit['threshold']:.4f}, out-of-fold sensitivity "
              f"{fit['oof_sensitivity']:.3f}, specificity {fit['oof_specificity']:.3f}", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(table_path, sep="\t", index=False, float_format="%.6g")
    inputs = [cfg.output("annotations") / n for n in ("bcss_tile_labels.parquet", "tiger_tile_labels.parquet",
              "bcnb_tile_labels.parquet", "camelyon_tile_labels.parquet", LESION_TABLE)]
    for path in [table_path, *model_paths.values()]:
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra={"step": "detector_fits", "detector": d})
    return 0


if __name__ == "__main__":
    sys.exit(main())
