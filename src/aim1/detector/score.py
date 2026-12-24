"""Score every G256l tile of every slide with each detector fit of its cohort.

Run from the root of the repository, after `source configs/env.sh`, when
`aim1.detector.train` has written the fits:

    uv run python -m aim1.detector.score

The fits for each packed CTransPath-CHIEF cache:

- tcga_brca: tcga_0 to tcga_4 (the bags of split k use fit tcga_k);
- camelyon16 and camelyon17: camelyon_0 to camelyon_6 (split j uses fit camelyon_j);
- bcnb: final (A4 is scored on the BCNB test split only);
- tiger: final and tcga_0 to tcga_4, for the WSIBULK false-positive rate.

Output: `paths.outputs.detector`/scores/<cohort>/<fit>.npy, the float32 tumor probability of
each row of the packed cache (its `ctranspath_index.tsv` gives the rows of each slide), with
provenance. A tile is flagged when its probability is at least the fit's threshold (fits.tsv).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

CHUNK_ROWS = 262144
TCGA_FITS = [f"tcga_{k}" for k in range(5)]
FITS_FOR = {"tcga_brca": TCGA_FITS, "camelyon16": [f"camelyon_{j}" for j in range(7)],
            "camelyon17": [f"camelyon_{j}" for j in range(7)], "bcnb": ["final"], "tiger": ["final", *TCGA_FITS]}


def load_model(path) -> dict:
    with np.load(path) as m:
        return {k: m[k] for k in ("coef", "intercept", "mean", "scale")}


def tumor_probability(X: np.ndarray, model: dict, chunk: int = CHUNK_ROWS) -> np.ndarray:
    """The detector probability of each row of X (standardize, then the linear head), in chunks."""
    coef = np.asarray(model["coef"], dtype=np.float32)
    mean, scale = np.asarray(model["mean"], dtype=np.float32), np.asarray(model["scale"], dtype=np.float32)
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), chunk):
        z = ((np.asarray(X[i:i + chunk], dtype=np.float32) - mean) / scale) @ coef + float(model["intercept"])
        out[i:i + chunk] = expit(z)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohorts", nargs="+", default=list(FITS_FOR), help="packed caches to score")
    args = parser.parse_args(argv)
    cfg = load_config()
    det, packed = cfg.output("detector"), cfg.output("packed")
    fits = pd.read_csv(det / "fits.tsv", sep="\t").set_index("fit")
    for cohort in args.cohorts:
        X = np.load(packed / cohort / "ctranspath.npy", mmap_mode="r")
        for fit in FITS_FOR[cohort]:
            out = check_output(cfg, det / "scores" / cohort / f"{fit}.npy")
            p = tumor_probability(X, load_model(det / "fits" / f"{fit}.npz"))
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, p)
            write_provenance(out, inputs=[det / "fits" / f"{fit}.npz", packed / cohort / "ctranspath_index.tsv"],
                             config_path=cfg.path, extra={"step": "detector_scores", "cohort": cohort, "fit": fit,
                                                          "threshold": float(fits.at[fit, "threshold"])})
            print(f"{cohort} {fit}: {len(p)} tiles, {np.mean(p >= fits.at[fit, 'threshold']):.3f} flagged", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
