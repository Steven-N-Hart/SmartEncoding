"""A0 retrieval for R1 (histotype, the labels of T1) and R2 (PAM50, the labels of T5).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.retrieval --out $W/retrieval/v1

A bag is a patient. Its embedding is the mean of the embeddings of all its tiles (A0). The
query bags are the labelled inner-validation bags of an outer fold, and the database is the
labelled training bags of the same outer fold. The label of a query is
the label of the database bag with the highest cosine similarity (top-1; ties go to the first
bag in the sorted order of the bag names). No model is fitted.

Over the five outer folds, every labelled patient is a query once. The raw result of each query
(the neighbour, its similarity and the predicted label) is written to one file for each
retrieval task and encoder; the metrics are calculated from these files: the macro-F1
over the classes of the task, and the top-1 accuracy. The outer-fold retrieval (query = the outer
test fold, database = the other folds) is in `aim1.analysis.retrieval_delta`.

`bag_means` takes any bag with its tile positions, so the retrieval of a sparse arm (`aim1.analysis.retrieval_cells`) uses
the same code with the mean over the selected tiles.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import TaskBag, grid_of, load_task, n_folds, task_splits

COLUMNS = ["task", "cohort", "encoder", "grid", "arm", "budget_kind", "budget_value", "outer_fold", "split",
           "patient_id", "y_true", "y_pred", "neighbor_id", "neighbor_similarity", "n_database"]


def bag_means(features: dict[str, np.ndarray], bags: list[TaskBag]) -> np.ndarray:
    """(B, d) mean embedding of every tile of each bag, summed in float64."""
    out = np.empty((len(bags), next(iter(features.values())).shape[1]))
    for i, b in enumerate(bags):
        x = features[b.cohort]
        total = sum(np.asarray(x[s:s + n]).sum(axis=0, dtype=np.float64) for s, n in zip(b.starts, b.sizes))
        out[i] = total / b.n
    return out


def cosine_top1(query: np.ndarray, database: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The row of the database with the highest cosine similarity to each query, and the similarity."""
    q = query / np.linalg.norm(query, axis=1, keepdims=True)
    d = database / np.linalg.norm(database, axis=1, keepdims=True)
    sim = q @ d.T
    top = np.argmax(sim, axis=1)
    return top, sim[np.arange(len(q)), top]


def retrieve(bags: list[TaskBag], means: np.ndarray, outer_fold: int, folds: int) -> pd.DataFrame:
    """The top-1 retrieval of the inner-validation bags of one outer fold against its training bags.
    `bags` have the labels of the retrieval task; `means` has one row for each of them."""
    position = {id(b): i for i, b in enumerate(bags)}
    split = task_splits(sorted(bags, key=lambda b: b.name), outer_fold, folds)
    query, database = split["inner_val"], split["train"]
    rows = lambda group: [position[id(b)] for b in group]
    top, sim = cosine_top1(means[rows(query)], means[rows(database)])
    return pd.DataFrame({"outer_fold": outer_fold, "patient_id": [b.name for b in query],
                         "y_true": [b.y for b in query], "y_pred": [database[t].y for t in top],
                         "neighbor_id": [database[t].name for t in top], "neighbor_similarity": sim,
                         "n_database": len(database)})


def retrieval_metrics(frame: pd.DataFrame, classes) -> dict:
    """The macro-F1 over the classes of the task, and the top-1 accuracy, of pooled queries."""
    labels = list(range(len(classes)))
    y, p = frame["y_true"].astype(int), frame["y_pred"].astype(int)
    return {"macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
            "top1": float((y == p).mean()), "n_query": int(len(frame))}


def retrieval_task(cfg, name: str, encoder: str, bags: list[TaskBag], means: np.ndarray) -> pd.DataFrame:
    """The queries of all outer folds for one retrieval task and encoder, as rows of COLUMNS."""
    label_task = cfg["analysis"]["retrieval"][name]["labels"]
    cohorts = cfg["training"]["tasks"][label_task]["cohorts"]
    k = n_folds(cfg, cohorts)
    frames = [retrieve(bags, means, fold, k) for fold in range(k)]
    out = pd.concat(frames, ignore_index=True)
    return out.assign(task=name, cohort=cohorts[0], encoder=encoder, grid=grid_of(cfg, encoder), arm="A0",
                      budget_kind="all", budget_value=1.0, split="inner_val")[COLUMNS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    parser.add_argument("--encoders", nargs="+", default=["all"])
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    encoders = list(cfg["cache_audit"]["embedding_dim"]) if args.encoders == ["all"] else args.encoders
    out.mkdir(parents=True)
    summary, inputs = [], []
    for encoder in encoders:
        means = None
        for name, spec in cfg["analysis"]["retrieval"].items():
            bags, features = load_task(cfg, spec["labels"], encoder)
            if means is None:   # the bags and the packed cache do not depend on the label column
                means = bag_means(features, bags)
            task = cfg["training"]["tasks"][spec["labels"]]
            frame = retrieval_task(cfg, name, encoder, bags, means)
            frame.to_parquet(out / f"{name}__{encoder}__A0__inner_val.parquet", index=False)
            pooled = retrieval_metrics(frame, task["classes"])
            summary.append({"task": name, "encoder": encoder, "split": "inner_val", **pooled})
            for fold, part in frame.groupby("outer_fold"):
                summary.append({"task": name, "encoder": encoder, "split": f"inner_val_fold{fold}",
                                **retrieval_metrics(part, task["classes"])})
            inputs += [cfg.output("packed") / c / f"{encoder}_index.tsv" for c in task["cohorts"]]
            print(f"{name} {encoder}: macro-F1 {pooled['macro_f1']:.3f}, top-1 {pooled['top1']:.3f}, "
                  f"{pooled['n_query']} queries", flush=True)
    table = out / "summary.tsv"
    pd.DataFrame(summary).to_csv(table, sep="\t", index=False, float_format="%.6g")
    for p in sorted(out.glob("*.parquet")) + [table]:
        write_provenance(p, inputs=sorted(set(inputs)), config_path=cfg.path, extra={"step": "retrieval", "split": "inner_val"})
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
