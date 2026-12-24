"""The fold maps and the fold report.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.splits.make_splits

It writes to `paths.outputs.splits`, each with a provenance file:

- `tcga_folds.tsv`: patient_id, site, outer_fold, inner_val_fold. One map for
  all TCGA-BRCA tasks, made by PreservedSiteCV (the pinned clone of
  `preserved_site_cv`): 5 folds, each site in one fold, balanced on ER status.
  `inner_val_fold` is the inner-validation fold when the patient's fold is the
  outer test fold: (outer_fold + 1) mod 5.
- `camelyon_folds.tsv`: cohort, slide_id, patient_id, site, outer_fold,
  inner_val_fold. One fold for each center-cohort group, numbered in the order
  of `splits.camelyon_groups`; inner validation (j + 1) mod 7.
- `tcga_fold_report.tsv`, `camelyon_fold_report.tsv`: the rows, sites and
  each class of each task, by outer fold.

The fold maps come from the label tables and manifests.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.labels.build_labels import TASKS
from aim1.versions import check_clone, git_commit
from aim1.provenance import write_provenance

BALANCE_CLASSES = {1: "Positive", 0: "Negative"}


# --- PreservedSiteCV --------------------------------------------------------------

def load_generate(repo_dir: str | Path, commit: str | None = None) -> Callable:
    """`preservedsite.crossfolds.generate` from the clone, after a check that the
    clone is at `commit` (default: its own HEAD) with no changed content or new file.
    Executable bits are ignored because this module is imported, not executed.
    It writes no bytecode into the clone."""
    repo = Path(repo_dir)
    check_clone(repo, commit or git_commit(repo), ignore_filemode=True)
    spec = importlib.util.spec_from_file_location("preservedsite_crossfolds", repo / "preservedsite" / "crossfolds.py")
    module = importlib.util.module_from_spec(spec)
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module.generate


# --- Fold maps --------------------------------------------------------------------

def tcga_fold_map(patients: pd.DataFrame, folds: int, generate: Callable, randomseed: int,
                  timelimit: float) -> pd.DataFrame:
    """One fold for each site. `patients` has patient_id, site and
    balance ("Positive", "Negative" or missing); PreservedSiteCV balances the
    two classes over the folds."""
    data = patients.sort_values("patient_id").reset_index(drop=True)[["patient_id", "site", "balance"]].copy()
    data["balance"] = data["balance"].astype(object).where(data["balance"].notna(), None)
    out = generate(data, "balance", list(BALANCE_CLASSES.values()), crossfolds=folds, target_column="fold",
                   patient_column="patient_id", site_column="site", timelimit=timelimit, randomseed=randomseed)
    if out["fold"].isna().any():
        raise RuntimeError("PreservedSiteCV left a site without a fold")
    outer = out["fold"].astype(int) - 1
    return pd.DataFrame({"patient_id": out["patient_id"], "site": out["site"],
                         "outer_fold": outer, "inner_val_fold": (outer + 1) % folds})


def camelyon_fold_map(slides: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """The fold of a slide is the position of its center-cohort group
    (`site`) in `groups`. The slides of a patient must be in one group."""
    unknown = sorted(set(slides["site"]) - set(groups))
    if unknown:
        raise ValueError(f"CAMELYON group not in splits.camelyon_groups: {', '.join(unknown)}")
    spread = slides.groupby("patient_id")["site"].nunique()
    if (spread > 1).any():
        raise ValueError(f"Patients with slides in two groups: {', '.join(spread[spread > 1].index)}")
    outer = slides["site"].map({g: j for j, g in enumerate(groups)})
    return slides[["cohort", "slide_id", "patient_id", "site"]].assign(
        outer_fold=outer, inner_val_fold=(outer + 1) % len(groups))


# --- The fold report --------------------------------------------------------

def fold_report(folds: pd.DataFrame, labels: pd.DataFrame, on: str, tasks: Iterable[str],
                unit: str = "patients") -> pd.DataFrame:
    """For each outer fold: the rows, the sites, and the count of each class of each task."""
    tasks = [t for t in tasks if t in labels]
    merged = folds.merge(labels[[on, *tasks]], on=on, how="left")
    classes = {t: sorted(merged[t].dropna().astype(str).unique()) for t in tasks}
    rows = []
    for k, part in merged.groupby("outer_fold"):
        rows.append((k, "rows", unit, len(part)))
        rows.append((k, "sites", "sites", part["site"].nunique()))
        for t in tasks:
            counts = part[t].dropna().astype(str).value_counts()
            rows += [(k, t, c, int(counts.get(c, 0))) for c in classes[t]]
            rows.append((k, t, "NA", int(part[t].isna().sum())))
    return pd.DataFrame(rows, columns=["outer_fold", "column", "value", "count"])


def _summary(report: pd.DataFrame, task: str) -> str:
    wide = report[report["column"].isin(["rows", "sites", task])].pivot_table(
        index="outer_fold", columns=["column", "value"], values="count", aggfunc="sum")
    return wide.to_string()


# --- Main -------------------------------------------------------------------------

def build() -> dict[str, pd.DataFrame]:
    cfg = load_config()
    s = cfg["splits"]
    out_dir = cfg.output("splits")
    names = ("tcga_folds", "camelyon_folds", "tcga_fold_report", "camelyon_fold_report")
    paths = {n: out_dir / f"{n}.tsv" for n in names}

    p = cfg["preserved_site_cv"]
    generate = load_generate(p["repo_dir"], p["commit"])
    labels_dir, manifests = cfg.output("labels"), cfg.output("manifests")
    inputs = [labels_dir / "tcga_labels.parquet", labels_dir / "camelyon_labels.parquet",
              *(manifests / f"{c}.tsv" for c in ("tcga_brca", "camelyon16", "camelyon17"))]

    tcga_labels = pd.read_parquet(inputs[0])
    sites = pd.read_csv(inputs[2], sep="\t", dtype=str).drop_duplicates("patient_id")[["patient_id", "site"]]
    task = s["tcga_balance_task"]
    data = tcga_labels[["patient_id", task]].merge(sites, on="patient_id", how="inner")
    data["balance"] = data[task].astype(object).map(BALANCE_CLASSES)
    tcga = tcga_fold_map(data, s["tcga_folds"], generate, randomseed=seeds.seed("folds", cohort="tcga_brca") % 2**31,
                         timelimit=s["cplex_timelimit_s"])

    camelyon_labels = pd.read_parquet(inputs[1])
    centers = pd.concat([pd.read_csv(m, sep="\t", dtype=str)[["slide_id", "site"]] for m in inputs[3:]])
    camelyon = camelyon_fold_map(camelyon_labels.merge(centers, on="slide_id", how="inner"), s["camelyon_groups"])

    tables = {
        "tcga_folds": tcga,
        "camelyon_folds": camelyon,
        "tcga_fold_report": fold_report(tcga, tcga_labels, "patient_id", [t for t in TASKS if t.startswith("T")]),
        "camelyon_fold_report": fold_report(camelyon, camelyon_labels, "slide_id", ["stratum", "F1", "F2"],
                                            unit="slides"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(paths[name], sep="\t", index=False)
        write_provenance(paths[name], inputs=inputs, config_path=cfg.path)
    print("TCGA-BRCA folds (balanced on " + task + "):\n" + _summary(tables["tcga_fold_report"], task), flush=True)
    print("CAMELYON folds:\n" + _summary(tables["camelyon_fold_report"], "F1"), flush=True)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
