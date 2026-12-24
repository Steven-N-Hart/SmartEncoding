"""Arm A6, the attention oracle. The module reuses the trainer of `aim1.train.train_mil` and the selection
code of `aim1.select.arms`.

Run from the root of the repository, after `source configs/env.sh`. The run list comes from
`aim1.train.estar_runs` with `--arms A6`. One worker for each GPU, as `aim1.train.runner`:

    nohup uv run python -m aim1.train.a6_oracle --runs <run list> --worker 0 --workers 8 --gpu 0 \\
        --fits-per-gpu 8 --splits inner_val outer_test > $D/logs/<block>_worker0.log 2>&1 &

A6 takes the b tiles of a bag with the highest raw attention of the A0 gated ABMIL model of seed 0
for the same task, encoder and outer fold (`selection.a6_score`, `training.attention`), at the
configuration that the A0 search selected for ABMIL in that fold (`aim1.train.runs.best_hp`). It
uses this attention also when mean pooling is the A0 choice; the run trains the
aggregator of its own run key on the A6 tiles. The attention is the output of `aim1.train.train_mil`,
`paths.outputs.runs`/attention/<A0 run key>/<cohort>.npy. Every bag of a run (training, inner
validation and test) takes its tiles from the model of the run's outer fold. That model did not
train on the inner-validation or the test bags.

The selection is `aim1.select.arms.top_score` with the attention as the score, so tiles with the
same score are in random order. A6 is deterministic up to ties, so a bag has one test draw (draw
0), as A5 and A7 have. The order of ties in a training bag uses the key of the trainer's training
draws (train_bag|cohort|bag|grid|A6|budget|-|epoch|seed_index); in an inner-validation or test bag
it uses the key of the bag index store (test_bag|cohort|bag|grid|A6|budget|0). A6 has no stored
bags: each run takes the tiles from the attention. Training, early stopping, class weights, the
threshold and the prediction rows are those of `aim1.train.train_mil.run`.

In the secondary regime a run does not train. It applies the saved A0 model of its own cell (task,
encoder, aggregator, fold, seed and configuration; `paths.outputs.runs`/models/<A0 run key>.pt) to
the A6 tiles and takes the threshold from that model, as `train_mil.run` does for the other arms.
The tiles are the same as in the primary regime. The list comes from `aim1.train.estar_runs` with
`--arms A6 --regimes secondary`, and the A0 block must have run first.

The workers, records and checks are those of `aim1.train.runner` (`todo`): a complete run is
skipped, and a run that would overwrite an output stops the worker. The module stops if
the code has changes that are not committed, or if the list has a run that is not A6.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aim1 import seeds
from aim1.analysis.metrics import youden_threshold
from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty, provenance_path, write_provenance
from aim1.select.arms import top_score
from aim1.train.aggregators import build
from aim1.train.datasets import TaskBag, budget_tiles, embed, grid_of, n_folds, task_splits
from aim1.train.registry import RunSpec, new_record, now, read_runs, write_record
from aim1.train.runner import SPLIT_NAMES, todo
from aim1.train.runs import best_hp
from aim1.train.train_mil import _cached, _tmp, budget_fields, class_weights, fit, label_value, predict

ARM = "A6"
ATTENTION_CACHE = 4   # attention tables (one A0 run each) that a worker process keeps in memory
_STATE: dict = {}


def attention_run(cfg, spec: RunSpec, pred_dir: Path) -> RunSpec:
    """The A0 run whose attention ranks the tiles of an A6 run."""
    att = cfg["training"]["attention"]
    hp = best_hp(Path(pred_dir), cfg, spec.task, spec.encoder, att["aggregator"], spec.outer_fold)
    return RunSpec(spec.task, spec.encoder, att["aggregator"], att["arm"], "all", "none", spec.outer_fold,
                   int(att["seed"]), hp)


def attention_paths(runs_dir: Path, key: str, cohorts) -> list[Path]:
    return [Path(runs_dir) / "attention" / key / f"{c}.npy" for c in cohorts]


def read_attention(runs_dir: Path, key: str, cohorts) -> dict[str, np.ndarray]:
    """The raw attention of every packed row of each cohort."""
    return {c: np.load(p) for c, p in zip(cohorts, attention_paths(runs_dir, key, cohorts))}


def bag_score(bag: TaskBag, attention: dict[str, np.ndarray]) -> np.ndarray:
    """The attention of the tiles of a bag, in bag order."""
    score = attention[bag.cohort][bag.rows()]
    if not np.isfinite(score).all():
        raise ValueError(f"{bag.cohort} {bag.name}: a tile has no attention")
    return score


def a6_tiles(bag: TaskBag, budget: str, budgets: dict, score: np.ndarray, seed: int) -> np.ndarray:
    """The bag positions of the b tiles with the highest attention."""
    return top_score(bag.bag, budget_tiles(bag, budget, budgets), seed, {"score": score})


def run_a6(spec: RunSpec, cfg, bags: list[TaskBag], features: dict[str, np.ndarray],
           attention: dict[str, np.ndarray], pred_dir: Path, device: str = "cpu", splits=("inner_val",),
           inputs=(), runs_dir: Path | None = None) -> dict:
    """Do one A6 run and write its predictions. Returns a summary (best epoch, threshold, rows).
    A secondary-regime run applies the saved A0 model from `runs_dir` instead of training."""
    if spec.arm != ARM or spec.regime not in ("primary", "secondary"):
        raise ValueError(f"{spec.key} is not an A6 run")
    if spec.regime == "secondary" and runs_dir is None:
        raise ValueError(f"{spec.key}: a secondary-regime run needs runs_dir for the A0 model")
    t = cfg["training"]
    task = t["tasks"][spec.task]
    classes = list(task["classes"])
    grid = grid_of(cfg, spec.encoder)
    parts = task_splits(bags, spec.outer_fold, n_folds(cfg, task["cohorts"]))
    dim = next(iter(features.values())).shape[1]
    hp = t["hparam_grid"][spec.hp_index]
    scores, stored = {}, {}

    def score(b: TaskBag) -> np.ndarray:
        if (b.cohort, b.name) not in scores:
            scores[(b.cohort, b.name)] = bag_score(b, attention)
        return scores[(b.cohort, b.name)]

    def tiles(b: TaskBag) -> np.ndarray:
        """The tiles of an inner-validation or test bag: draw 0."""
        if (b.cohort, b.name) not in stored:
            s = seeds.seed("test_bag", cohort=b.cohort, bag=b.name, grid=grid, arm=ARM, budget=spec.budget, draw=0)
            stored[(b.cohort, b.name)] = a6_tiles(b, spec.budget, cfg["budgets"], score(b), s)
        return stored[(b.cohort, b.name)]

    def test_input(b: TaskBag) -> np.ndarray:
        return embed(features, b, tiles(b))

    train_bags, val_bags = parts["train"], parts["inner_val"]
    val_y = np.array([b.y for b in val_bags], dtype=int)
    val_inputs = _cached(lambda: [test_input(b) for b in val_bags])

    torch.manual_seed(seeds.seed("train_init", bag=spec.key, seed_index=spec.seed) % 2**63)
    result = {"best_epoch": None, "val_losses": []}
    if spec.regime == "secondary":
        saved = torch.load(Path(runs_dir) / "models" / f"{spec.a0().key}.pt", map_location=device,
                           weights_only=False)
        model = build(spec.aggregator, dim, len(classes), t["aggregators"][spec.aggregator]).to(device)
        model.load_state_dict(saved["state_dict"])
        threshold = saved["threshold_val"]
    else:
        train_y = np.array([b.y for b in train_bags], dtype=int)

        def train_input(i: int, epoch: int) -> np.ndarray:
            b = train_bags[i]
            s = seeds.seed("train_bag", cohort=b.cohort, bag=b.name, grid=grid, arm=ARM, budget=spec.budget,
                           epoch=epoch, seed_index=spec.seed)
            return embed(features, b, a6_tiles(b, spec.budget, cfg["budgets"], score(b), s))

        model = build(spec.aggregator, dim, len(classes), t["aggregators"][spec.aggregator])
        result = fit(model, train_input, train_y, val_inputs, val_y,
                     class_weights(train_y, len(classes), t["class_weights"]), hp["lr"], hp["weight_decay"],
                     int(t["max_epochs"]), int(t["early_stopping"]["patience"]),
                     lambda e: seeds.rng("train_order", bag=spec.key, epoch=e, seed_index=spec.seed), device)
        model = result["model"]
        threshold = float("nan")
        if len(classes) == 2:
            p, _ = predict(model, val_inputs(), device)
            threshold = youden_threshold(val_y, p[:, 1])

    commit = git_commit()
    kind, value = budget_fields(spec.budget)
    rows = []
    for split in splits:
        for b in parts[split]:
            p, _ = predict(model, [test_input(b)], device)
            rows.append({"run_key": spec.key, "task": spec.task, "cohort": b.cohort, "encoder": spec.encoder,
                         "grid": grid, "aggregator": spec.aggregator, "arm": spec.arm, "hp": spec.hp,
                         "budget_kind": kind, "budget_value": value, "n_tiles_used": len(tiles(b)),
                         "regime": spec.regime, "outer_fold": spec.outer_fold, "split": split,
                         "seed": spec.seed, "draw": 0, "patient_id": b.name, "y_true": label_value(b.y, classes),
                         **{f"score_{c}": float(p[0][i]) for i, c in enumerate(classes)},
                         "threshold_val": threshold, "best_epoch": result["best_epoch"],
                         "git_commit": commit, "config_hash": cfg.sha256})
    frame = pd.DataFrame(rows)
    if len(classes) == 2 and len(frame):
        frame["y_true"] = frame["y_true"].astype("Int8")

    out = Path(pred_dir) / f"{spec.key}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(_tmp(out), index=False)
    os.replace(_tmp(out), out)
    write_provenance(out, inputs=list(inputs), config_path=cfg.path,
                     extra={"step": "a6_oracle", "run": spec.key, "hp": hp, "best_epoch": result["best_epoch"],
                            "val_losses": result["val_losses"], "threshold_val": threshold, "splits": list(splits)})
    return {"best_epoch": result["best_epoch"], "threshold_val": threshold, "rows": len(frame)}


def a6_inputs(cfg, spec: RunSpec, attention_key: str, runs_dir: Path) -> list[Path]:
    """The small inputs of an A6 run, hashed in its provenance file, the attention of its A0 run and, in the
    secondary regime, the A0 model that it applies."""
    cohorts = cfg["training"]["tasks"][spec.task]["cohorts"]
    inputs = []
    for c in cohorts:
        lt = cfg["training"]["label_tables"][c]
        inputs += [cfg.output("labels") / lt["file"], cfg.output("bags") / c / "bags.tsv",
                   cfg.output("packed") / c / f"{spec.encoder}_index.tsv",
                   provenance_path(cfg.output("packed") / c / f"{spec.encoder}.npy")]
    if spec.regime == "secondary":
        inputs.append(Path(runs_dir) / "models" / f"{spec.a0().key}.pt")
    return list(dict.fromkeys(inputs + attention_paths(runs_dir, attention_key, cohorts)))


def _init(state: dict) -> None:
    from aim1.train.train_mil import TaskData

    _STATE.update(state)
    torch.set_num_threads(state["threads"])
    _STATE["cfg"] = load_config()
    _STATE["data"] = TaskData(_STATE["cfg"])
    _STATE["attention"] = {}


def _one(spec: RunSpec) -> tuple[str, str, str]:
    s, cfg = _STATE, _STATE["cfg"]
    record = new_record(spec, cfg.sha256, s["commit"], s["device"], s["gpu_name"], s["splits"])
    write_record(s["runs_dir"], record)
    try:
        cohorts = cfg["training"]["tasks"][spec.task]["cohorts"]
        a0 = attention_run(cfg, spec, s["pred_dir"])
        if a0.key not in s["attention"]:
            if len(s["attention"]) >= ATTENTION_CACHE:
                s["attention"].pop(next(iter(s["attention"])))
            s["attention"][a0.key] = read_attention(s["runs_dir"], a0.key, cohorts)
        bags, features = s["data"].task(spec.task, spec.encoder)
        summary = run_a6(spec, cfg, bags, features, s["attention"][a0.key], s["pred_dir"], s["device"], s["splits"],
                         a6_inputs(cfg, spec, a0.key, s["runs_dir"]), s["runs_dir"])
        record.update(status="complete", end=now(), **summary)
        message = f"best epoch {summary['best_epoch']}, {summary['rows']} rows"
    except Exception:
        record.update(status="failed", end=now(), error=traceback.format_exc())
        message = traceback.format_exc().strip().splitlines()[-1]
    write_record(s["runs_dir"], record)
    return spec.key, record["status"], message


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="the run list (aim1.train.estar_runs --arms A6)")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gpu", type=int, help="the GPU of this worker (default: the CPU)")
    parser.add_argument("--fits-per-gpu", type=int, help="default: training.fits_per_gpu")
    parser.add_argument("--splits", nargs="+", default=["inner_val"], choices=SPLIT_NAMES)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of each fit")
    parser.add_argument("--allow-dirty", action="store_true", help="run with code changes that are not committed")
    args = parser.parse_args(argv)
    if not 0 <= args.worker < args.workers:
        parser.error("give 0 <= --worker < --workers")
    if git_dirty() and not args.allow_dirty:
        print("STOP the code has changes that are not committed; commit them first")
        return 1
    cfg = load_config()
    runs_dir, pred_dir = cfg.output("runs"), cfg.output("predictions")
    runs = read_runs(args.runs)
    other = [r.key for r in runs if r.arm != ARM]
    if other:
        print(f"STOP {len(other)} runs are not A6 runs, for example {other[0]}")
        return 1
    mine, problems = todo(runs, args.worker, args.workers, runs_dir, pred_dir, args.splits)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1

    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    k = args.fits_per_gpu or int(cfg["training"]["fits_per_gpu"])
    mine.sort(key=lambda r: (r.encoder, r.task, r.outer_fold, r.budget, r.aggregator, r.seed, r.hp))
    print(f"worker {args.worker} of {args.workers}: {len(mine)} A6 runs to do on {gpu_name} ({device}), "
          f"{k} at a time; splits {', '.join(args.splits)}", flush=True)
    state = {"commit": git_commit(), "device": device, "gpu_name": gpu_name, "splits": list(args.splits),
             "runs_dir": runs_dir, "pred_dir": pred_dir, "threads": args.threads}
    failed = 0
    with mp.get_context("spawn").Pool(k, initializer=_init, initargs=(state,)) as pool:
        for i, (key, status, message) in enumerate(pool.imap_unordered(_one, mine, chunksize=1), 1):
            failed += status != "complete"
            print(f"[{i}/{len(mine)}] {status} {key}: {message}", flush=True)
    print(f"worker {args.worker}: {len(mine) - failed} complete, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
