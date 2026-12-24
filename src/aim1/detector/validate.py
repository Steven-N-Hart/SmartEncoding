"""The validation of the tumor detector.

Run from the root of the repository, after `source configs/env.sh`, when
`aim1.detector.train` has written the fits:

    uv run python -m aim1.detector.validate

- The tile sensitivity of the final fit inside the BCNB outlines of the test split
  (`bcnb_sensitivity`).
- The false-positive rate on the TIGER WSIBULK tissue tiles outside the tumor bulk, for the
  final fit and for each TCGA fit k: pooled, by center (Radboudumc, Jules Bordet) and, for
  Jules Bordet, by slide type (`tiger_bulk_false_positive_rate`).
- The held-out false-positive rate (and sensitivity) of each split fit: TCGA fit k on
  the BCSS and TIGER tiles of the TCGA sites in outer fold k; CAMELYON fit j on the tiles of
  group j (every tile, without the training cap) (`held_out_false_positive_rate`,
  `held_out_sensitivity`).
- BCNB has no "negative" polygons (Supplementary Methods, "Tumor detector (arm A4)"), so
  there is no rate; one row records this (`bcnb_negative_polygons`).

A rate is the share of tiles at or above the fit's threshold. Its 95 % interval comes from a
slide-level bootstrap (`detector.bootstrap` resamples, seed rule).

Output: `paths.outputs.detector`/validation.tsv, with provenance.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.detector.score import load_model, tumor_probability
from aim1.detector.train import annotation_rows, embeddings
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output


def slide_bootstrap(flags: np.ndarray, slides: np.ndarray, resamples: int, rng: np.random.Generator):
    """The pooled rate, and the 2.5 and 97.5 percentiles of the rate over slide resamples."""
    flags = np.asarray(flags, dtype=float)
    names, inverse = np.unique(slides, return_inverse=True)
    hit, n = np.bincount(inverse, weights=flags, minlength=len(names)), np.bincount(inverse, minlength=len(names))
    draw = rng.integers(0, len(names), size=(resamples, len(names)))
    rates = hit[draw].sum(axis=1) / n[draw].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(flags.mean()), float(low), float(high)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    cfg = load_config()
    det, A = cfg.output("detector"), cfg.output("annotations")
    out = check_output(cfg, det / "validation.tsv")
    fits = pd.read_csv(det / "fits.tsv", sep="\t").set_index("fit")
    folds = pd.read_csv(cfg.repo_path("inputs") / "tcga_folds.tsv", sep="\t")
    site_fold = dict(zip(folds["site"], folds["outer_fold"]))
    rows = annotation_rows(cfg)
    bulk = pd.read_parquet(A / "tiger_bulk_tile_labels.parquet")
    bulk = bulk[bulk["label"] == "outside_bulk"].assign(pack="tiger").reset_index(drop=True)
    bcnb_test = rows[(rows["source"] == "bcnb") & (rows["split"] == "test")].reset_index(drop=True)
    X_rows, X_bulk, X_test = embeddings(rows, cfg), embeddings(bulk, cfg), embeddings(bcnb_test, cfg)
    records = []

    def record(step, fit, subset, X, r, key=None):
        p = tumor_probability(X, load_model(det / "fits" / f"{fit}.npz"))
        flags = p >= fits.at[fit, "threshold"]
        rng = seeds.rng("detector_bootstrap", arm="A4", bag=f"{fit}/{subset}")
        groups = [("all", np.ones(len(r), bool))] + ([] if key is None else
                  [(f"{key}={v}", (r[key] == v).to_numpy()) for v in sorted(r[key].dropna().unique())])
        for name, m in groups:
            if not m.any():
                continue
            rate, low, high = slide_bootstrap(flags[m], r["slide"].astype(str).to_numpy()[m],
                                              cfg["detector"]["bootstrap"], rng)
            records.append({"step": step, "fit": fit, "subset": subset if name == "all" else f"{subset}, {name}",
                            "tiles": int(m.sum()), "slides": int(r.loc[m, "slide"].nunique()),
                            "rate": rate, "ci_low": low, "ci_high": high})

    record("bcnb_sensitivity", "final", "BCNB test split, inside the outlines", X_test, bcnb_test)
    for fit in ["final", *(f"tcga_{k}" for k in sorted(folds["outer_fold"].unique()))]:
        bulk_r = bulk.assign(center_type=(bulk["site"] + " " + bulk["slide_type"].fillna("")).str.strip())
        record("tiger_bulk_false_positive_rate", fit, "TIGER WSIBULK, outside the bulk", X_bulk, bulk_r, key="center_type")
    annotated = rows["source"].isin(["bcss", "tiger"])
    for k in sorted(folds["outer_fold"].unique()):
        m = (annotated & (rows["site"].map(site_fold) == k)).to_numpy()
        for y, step in ((0, "held_out_false_positive_rate"), (1, "held_out_sensitivity")):
            mm = m & (rows["y"] == y).to_numpy()
            if mm.any():
                record(step, f"tcga_{k}", f"BCSS and TIGER, TCGA sites of outer fold {k}", X_rows[mm],
                       rows[mm].reset_index(drop=True))
    camelyon = rows["source"].str.startswith("camelyon")
    for j in sorted(rows.loc[camelyon, "group"].dropna().unique()):
        m = (camelyon & (rows["group"] == j)).to_numpy()
        for y, step in ((0, "held_out_false_positive_rate"), (1, "held_out_sensitivity")):
            mm = m & (rows["y"] == y).to_numpy()
            record(step, f"camelyon_{int(j)}", f"CAMELYON group {int(j)}", X_rows[mm], rows[mm].reset_index(drop=True))
    records.append({"step": "bcnb_negative_polygons", "fit": "", "subset": "BCNB negative polygons", "tiles": 0, "slides": 0,
                    "rate": np.nan, "ci_low": np.nan, "ci_high": np.nan})
    table = pd.DataFrame(records)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    write_provenance(out, inputs=[det / "fits.tsv", *sorted((det / "fits").glob("*.npz")),
                                  A / "tiger_bulk_tile_labels.parquet", A / "bcnb_tile_labels.parquet"],
                     config_path=cfg.path, extra={"step": "detector_validation",
                                                  "bcnb_negative_polygons": "not applicable: BCNB has no negative polygons"})
    print(table[~table["subset"].str.contains(", ")].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
