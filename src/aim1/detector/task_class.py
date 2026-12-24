"""The compartment share and the class (focal or tissue-wide) of each task.

Run from the root of the repository, after `source configs/env.sh`, when
`aim1.detector.score` has scored the TCGA-BRCA tiles:

    uv run python -m aim1.detector.task_class

- TCGA-BRCA tasks T1 to T9: for each outer fold k, the training patients are the patients
  of the other folds. The compartment share of a slide is its share of G256l tissue tiles that
  fit tcga_k flags. The median is over the slides of the positive training patients (label 1),
  or of all labelled training patients for the multi-class T5.
- F1 and F2: the share is L / N on G256l from the CAMELYON annotations, over the positive
  training slides with exhaustive outlines of each CAMELYON outer group.
- A task is focal in a fold when the median is below `detector.focal_share` (5 %; Methods,
  "Tissue-wide and focal tasks"), and its class is the class of most folds (3 or more of the
  5 TCGA folds). T10, T11, R1 and R2 are tissue-wide by definition (Table 1); their shares
  are written for information.
- Slides that the slide quality control excludes are left out.

Outputs, in `paths.outputs.detector`: task_class.tsv and task_class_folds.tsv, with provenance.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

from aim1.annotations.camelyon import LESION_TABLE
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

TCGA_TASKS = [f"T{i}" for i in range(1, 10)]
BY_DEFINITION = ["T10", "T11"]


def fold_shares(tiles: pd.DataFrame) -> pd.Series:
    """The share of flagged tiles of each slide (columns slide, flag)."""
    return tiles.groupby("slide")["flag"].mean()


def majority_class(classes: list[str]) -> str:
    counts = Counter(classes)
    return max(counts, key=lambda c: (counts[c], c == "tissue-wide"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    cfg = load_config()
    det, focal_share = cfg.output("detector"), cfg["detector"]["focal_share"]
    outs = {n: check_output(cfg, det / n) for n in ("task_class.tsv", "task_class_folds.tsv")}
    locked = cfg.repo_path("inputs")
    fits = pd.read_csv(det / "fits.tsv", sep="\t").set_index("fit")
    labels = pd.read_parquet(cfg.output("labels") / "tcga_labels.parquet")
    manifest = pd.read_csv(cfg.output("manifests") / "tcga_brca.tsv", sep="\t")
    folds = pd.read_csv(locked / "tcga_folds.tsv", sep="\t")
    excluded = pd.read_csv(cfg.output("qc") / "excluded_slides_v2.csv")
    excluded = set(excluded.loc[excluded["status"] == "excluded", "slide_id"])
    index = pd.read_csv(cfg.output("packed") / "tcga_brca/ctranspath_index.tsv", sep="\t")
    index = index[~index["slide"].isin(excluded)]
    slide_patient = dict(zip(manifest["slide_id"], manifest["patient_id"]))
    index["patient_id"] = index["slide"].map(slide_patient)
    fold_of = dict(zip(folds["patient_id"], folds["outer_fold"]))

    rows = []
    for k in sorted(folds["outer_fold"].unique()):
        scores = np.load(det / "scores/tcga_brca" / f"tcga_{k}.npy", mmap_mode="r")
        threshold = fits.at[f"tcga_{k}", "threshold"]
        share = {r.slide: float(np.mean(scores[r.start:r.stop] >= threshold)) for r in index.itertuples()}
        train = index[index["patient_id"].map(fold_of) != k]
        for task in [*TCGA_TASKS, *BY_DEFINITION]:
            lab = dict(zip(labels["patient_id"], labels[task]))
            y = train["patient_id"].map(lab)
            use = y.notna() if task == "T5" else (y == 1)
            s = train.loc[use, "slide"].map(share)
            median = float(s.median())
            rows.append({"task": task, "fold": int(k), "slides": int(len(s)), "median_share": median,
                         "class": "focal" if median < focal_share else "tissue-wide"})

    lesions = pd.read_csv(cfg.output("annotations") / LESION_TABLE, sep="\t")
    clabels = pd.read_parquet(cfg.output("labels") / "camelyon_labels.parquet")
    cfolds = pd.read_csv(locked / "camelyon_folds.tsv", sep="\t")
    lesions = lesions[lesions["exhaustive"]].merge(clabels.rename(columns={"slide_id": "slide"}), on=["cohort", "slide"])
    lesions = lesions.merge(cfolds.rename(columns={"slide_id": "slide"})[["cohort", "slide", "outer_fold"]],
                            on=["cohort", "slide"])
    lesions["share"] = lesions["L_G256l"] / lesions["N_G256l"]
    for j in sorted(cfolds["outer_fold"].unique()):
        train = lesions[lesions["outer_fold"] != j]
        for task in ("F1", "F2"):
            s = train.loc[train[task] == 1, "share"]
            median = float(s.median())
            rows.append({"task": task, "fold": int(j), "slides": int(len(s)), "median_share": median,
                         "class": "focal" if median < focal_share else "tissue-wide"})

    per_fold = pd.DataFrame(rows)
    summary = []
    for task, r in per_fold.groupby("task", sort=False):
        by_def = task in BY_DEFINITION
        summary.append({"task": task, "class": "tissue-wide" if by_def else majority_class(list(r["class"])),
                        "by_definition": by_def, "focal_folds": int((r["class"] == "focal").sum()), "folds": len(r),
                        "median_shares": json.dumps([round(v, 4) for v in r["median_share"]])})
    summary = pd.DataFrame(summary)
    per_fold.to_csv(outs["task_class_folds.tsv"], sep="\t", index=False, float_format="%.6g")
    summary.to_csv(outs["task_class.tsv"], sep="\t", index=False)
    inputs = [det / "fits.tsv", *sorted((det / "scores/tcga_brca").glob("tcga_*.npy")),
              cfg.output("annotations") / LESION_TABLE, locked / "tcga_folds.tsv", locked / "camelyon_folds.tsv"]
    for path in outs.values():
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra={"step": "task_class", "focal_share": focal_share})
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
