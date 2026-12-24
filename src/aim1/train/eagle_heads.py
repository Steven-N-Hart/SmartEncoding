"""The EAGLE task heads. The module reuses the trainer of `aim1.train.train_mil`.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.train.eagle_heads runs --out $W/run_lists/v1/eagle_heads.tsv
    nohup uv run python -m aim1.train.eagle_heads fit --runs <run list> --worker 0 --workers 8 --gpu 0 \\
        --splits inner_val outer_test > $D/logs/eagle_heads_worker0.log 2>&1 &

The bags of a task are those of `aim1.train.datasets`: a patient on TCGA-BRCA and a slide on
CAMELYON, with the folds of the bag store. Each slide gives one row, its EAGLE embedding (the
mean Virchow2 class token of its 25 tiles). The head is the trainer's `mean` aggregator on
the mean of these rows, so a patient with several slides gets the mean of its slide embeddings: each
slide has the same weight, whatever its number of tiles.
Training, early stopping, class weights, the threshold and the seeds are those of
`aim1.train.train_mil`.

`runs` writes the run list: each task, outer fold and seed (`seeds.training_seeds.eagle`), with
the configuration that the A0 search selected for the same task, fold, Virchow2 and `mean`
(`aim1.train.runs.best_hp`), as for a sparse arm. The run key has the arm, budget and regime of
`eagle_heads` in configs/aim1.yaml.

`fit` does the runs of one worker, one at a time, as `aim1.train.runner` does: the same worker
split, records and checks. It skips a complete run and stops before it overwrites an output.
It stops if the code has changes that are not committed. EAGLE models are not kept
(`training.save_models`).
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from aim1 import seeds
from aim1.analysis.metrics import youden_threshold
from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty, provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.train.aggregators import build
from aim1.train.datasets import TaskBag, class_index, embed, n_folds, task_splits
from aim1.train.registry import RunSpec, new_record, now, read_runs, write_record, write_runs
from aim1.train.runner import SPLIT_NAMES, todo
from aim1.train.runs import best_hp
from aim1.train.train_mil import _tmp, budget_fields, class_weights, fit, label_value, predict


def read_embeddings(path: Path, tiles: int) -> tuple[list[str], np.ndarray]:
    """The slides of an EAGLE output file (sorted) and their embeddings (float32, one row each)."""
    names, rows = [], []
    with h5py.File(path, "r") as f:
        for name in sorted(f.keys()):
            g = f[name]
            if g.attrs.get("selection_unit") != "slide" or g["coords"].shape != (tiles, 2):
                raise ValueError(f"{path} {name}: not {tiles} tiles selected for the slide")
            names.append(name)
            rows.append(np.asarray(g["embedding"], dtype=np.float32))
    x = np.stack(rows)
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: an embedding is not finite")
    return names, x


def load_eagle_task(cfg, task: str) -> tuple[list[TaskBag], dict[str, np.ndarray]]:
    """The bags of a task, with one row for each slide: its EAGLE embedding."""
    spec = cfg["training"]["tasks"][task]
    tiles = int(cfg["eagle_run"]["tiles"])
    bags, features = [], {}
    for cohort in spec["cohorts"]:
        lt = cfg["training"]["label_tables"][cohort]
        labels = pd.read_parquet(cfg.output("labels") / lt["file"])
        if "cohort" in labels.columns:
            labels = labels[labels["cohort"] == cohort]
        labels = dict(zip(labels[lt["key"]].astype(str), labels[task]))
        names, x = read_embeddings(Path(cfg["eagle_heads"]["features"]) / f"{cohort}.h5", tiles)
        row = {s: i for i, s in enumerate(names)}
        table = pd.read_csv(cfg.output("bags") / cohort / "bags.tsv", sep="\t", dtype={"bag": str, "slide": str})
        for name, r in table.sort_values(["bag", "slide"]).groupby("bag", sort=True):
            slides = tuple(r["slide"].astype(str))
            missing = [s for s in slides if s not in row]
            if missing:
                raise ValueError(f"{cohort} {name}: {missing[0]} has no EAGLE embedding")
            folds = set(r["outer_fold"].astype(int))
            if len(folds) != 1:
                raise ValueError(f"{cohort} {name}: the slides of the bag are in folds {sorted(folds)}")
            bags.append(TaskBag(cohort, str(name), slides, (1,) * len(slides), tuple(row[s] for s in slides),
                                folds.pop(), class_index(labels.get(str(name)), spec["classes"])))
        features[cohort] = x
    return bags, features


class EagleData:
    """The parts of `train_mil.TaskData` that a final EAGLE head uses: the bags of a task with one row for
    each slide, read once, and the mean of the slide rows of a bag (the input of the `mean` head)."""

    def __init__(self, cfg):
        self.cfg, self._tasks = cfg, {}

    def task(self, task: str, encoder: str) -> tuple[list[TaskBag], dict[str, np.ndarray]]:
        if encoder != self.cfg["eagle_heads"]["encoder"]:
            raise ValueError(f"EAGLE embeds with {self.cfg['eagle_heads']['encoder']}, not {encoder}")
        if task not in self._tasks:
            self._tasks[task] = load_eagle_task(self.cfg, task)
        return self._tasks[task]

    def mean(self, features: dict[str, np.ndarray], bag: TaskBag, encoder: str) -> np.ndarray:
        return embed(features, bag).mean(0, keepdims=True)


def eagle_runs(cfg, pred_dir: Path, tasks=None) -> list[RunSpec]:
    """The run list of the EAGLE heads: each task, outer fold and seed, with the A0 configuration of the cell."""
    e = cfg["eagle_heads"]
    t = cfg["training"]
    runs = []
    for task in tasks or list(t["tasks"]):
        for fold in range(n_folds(cfg, t["tasks"][task]["cohorts"])):
            hp = best_hp(pred_dir, cfg, task, e["encoder"], e["aggregator"], fold)
            for seed in range(int(cfg["seeds"]["training_seeds"]["eagle"])):
                runs.append(RunSpec(task, e["encoder"], e["aggregator"], e["arm"], e["budget"], e["regime"],
                                    fold, seed, hp))
    return runs


def is_eagle(cfg, spec: RunSpec) -> bool:
    e = cfg["eagle_heads"]
    return (spec.encoder, spec.aggregator, spec.arm, spec.budget, spec.regime) == (
        e["encoder"], e["aggregator"], e["arm"], e["budget"], e["regime"])


def run_eagle(spec: RunSpec, cfg, bags: list[TaskBag], features: dict[str, np.ndarray], pred_dir: Path,
              device: str = "cpu", splits=("inner_val",)) -> dict:
    """Do one EAGLE head run and write its predictions. Returns a summary (best epoch, threshold, rows)."""
    if not is_eagle(cfg, spec):
        raise ValueError(f"{spec.key} is not an EAGLE head run (eagle_heads in the configuration)")
    t, e = cfg["training"], cfg["eagle_heads"]
    task = t["tasks"][spec.task]
    classes = list(task["classes"])
    parts = task_splits(bags, spec.outer_fold, n_folds(cfg, task["cohorts"]))
    hp = t["hparam_grid"][spec.hp_index]
    tiles = int(cfg["eagle_run"]["tiles"])

    def x(b: TaskBag) -> np.ndarray:
        return embed(features, b).mean(0, keepdims=True)

    train_bags, val_bags = parts["train"], parts["inner_val"]
    train_x, val_x = [x(b) for b in train_bags], [x(b) for b in val_bags]
    train_y = np.array([b.y for b in train_bags], dtype=int)
    val_y = np.array([b.y for b in val_bags], dtype=int)
    dim = next(iter(features.values())).shape[1]

    torch.manual_seed(seeds.seed("train_init", bag=spec.key, seed_index=spec.seed) % 2**63)
    model = build(spec.aggregator, dim, len(classes), t["aggregators"][spec.aggregator])
    result = fit(model, lambda i, epoch: train_x[i], train_y, lambda: val_x, val_y,
                 class_weights(train_y, len(classes), t["class_weights"]), hp["lr"], hp["weight_decay"],
                 int(t["max_epochs"]), int(t["early_stopping"]["patience"]),
                 lambda ep: seeds.rng("train_order", bag=spec.key, epoch=ep, seed_index=spec.seed), device)
    model = result["model"]
    threshold = float("nan")
    if len(classes) == 2:
        p, _ = predict(model, val_x, device)
        threshold = youden_threshold(val_y, p[:, 1])

    commit = git_commit()
    kind, value = budget_fields(spec.budget)
    rows = []
    for split in splits:
        split_bags = parts[split]
        p, _ = predict(model, [x(b) for b in split_bags], device)
        for b, prob in zip(split_bags, p):
            rows.append({"run_key": spec.key, "task": spec.task, "cohort": b.cohort, "encoder": spec.encoder,
                         "grid": e["grid"], "aggregator": spec.aggregator, "arm": spec.arm, "hp": spec.hp,
                         "budget_kind": kind, "budget_value": value, "n_tiles_used": tiles * len(b.slides),
                         "regime": spec.regime, "outer_fold": spec.outer_fold, "split": split,
                         "seed": spec.seed, "draw": 0, "patient_id": b.name, "y_true": label_value(b.y, classes),
                         **{f"score_{c}": float(prob[i]) for i, c in enumerate(classes)},
                         "threshold_val": threshold, "best_epoch": result["best_epoch"],
                         "git_commit": commit, "config_hash": cfg.sha256})
    frame = pd.DataFrame(rows)
    if len(classes) == 2 and len(frame):
        frame["y_true"] = frame["y_true"].astype("Int8")

    out = Path(pred_dir) / f"{spec.key}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(_tmp(out), index=False)
    os.replace(_tmp(out), out)
    inputs = []
    for c in task["cohorts"]:
        h5 = Path(e["features"]) / f"{c}.h5"
        inputs += [cfg.output("labels") / t["label_tables"][c]["file"], cfg.output("bags") / c / "bags.tsv",
                   h5, provenance_path(h5)]
    write_provenance(out, inputs=list(dict.fromkeys(inputs)), config_path=cfg.path,
                     extra={"step": "eagle_heads", "run": spec.key, "hp": hp, "best_epoch": result["best_epoch"],
                            "val_losses": result["val_losses"], "threshold_val": threshold, "splits": list(splits)})
    return {"best_epoch": result["best_epoch"], "threshold_val": threshold, "rows": len(frame)}


def main_runs(args) -> int:
    cfg = load_config()
    out = check_output(cfg, args.out)
    runs = eagle_runs(cfg, cfg.output("predictions"), None if args.tasks == ["all"] else args.tasks)
    write_runs(runs, out)
    write_provenance(out, config_path=cfg.path, extra={"step": "eagle_heads", "runs": len(runs), "args": vars(args)})
    print(f"{len(runs)} runs: {out}")
    return 0


def main_fit(args) -> int:
    if git_dirty() and not args.allow_dirty:
        print("STOP the code has changes that are not committed; commit them first")
        return 1
    cfg = load_config()
    runs_dir, pred_dir = cfg.output("runs"), cfg.output("predictions")
    runs = read_runs(args.runs)
    other = [r.key for r in runs if not is_eagle(cfg, r)]
    if other:
        print(f"STOP {len(other)} runs are not EAGLE head runs, for example {other[0]}")
        return 1
    mine, problems = todo(runs, args.worker, args.workers, runs_dir, pred_dir, args.splits)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1
    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    torch.set_num_threads(args.threads)
    mine.sort(key=lambda r: (r.task, r.outer_fold, r.seed))
    print(f"worker {args.worker} of {args.workers}: {len(mine)} EAGLE head runs to do on {gpu_name} ({device}); "
          f"splits {', '.join(args.splits)}", flush=True)
    commit, tasks, failed = git_commit(), {}, 0
    for i, spec in enumerate(mine, 1):
        record = new_record(spec, cfg.sha256, commit, device, gpu_name, args.splits)
        write_record(runs_dir, record)
        try:
            if spec.task not in tasks:
                tasks[spec.task] = load_eagle_task(cfg, spec.task)
            summary = run_eagle(spec, cfg, *tasks[spec.task], pred_dir, device, args.splits)
            record.update(status="complete", end=now(), **summary)
            message = f"best epoch {summary['best_epoch']}, {summary['rows']} rows"
        except Exception:
            record.update(status="failed", end=now(), error=traceback.format_exc())
            message = traceback.format_exc().strip().splitlines()[-1]
        write_record(runs_dir, record)
        failed += record["status"] != "complete"
        print(f"[{i}/{len(mine)}] {record['status']} {spec.key}: {message}", flush=True)
    print(f"worker {args.worker}: {len(mine) - failed} complete, {failed} failed", flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("runs", help="write the run list")
    r.add_argument("--out", required=True, help="the new run list (TSV)")
    r.add_argument("--tasks", nargs="+", default=["all"])
    f = sub.add_parser("fit", help="do the runs of one worker")
    f.add_argument("--runs", required=True, help="the run list (`runs`)")
    f.add_argument("--worker", type=int, default=0)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--gpu", type=int, help="the GPU of this worker (default: the CPU)")
    f.add_argument("--splits", nargs="+", default=["inner_val"], choices=SPLIT_NAMES)
    f.add_argument("--threads", type=int, default=4, help="CPU threads")
    f.add_argument("--allow-dirty", action="store_true", help="run with code changes that are not committed")
    args = parser.parse_args(argv)
    if args.command == "fit" and not 0 <= args.worker < args.workers:
        parser.error("give 0 <= --worker < --workers")
    return main_runs(args) if args.command == "runs" else main_fit(args)


if __name__ == "__main__":
    sys.exit(main())
