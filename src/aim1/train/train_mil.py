"""One run of the trainer. One code path serves A0 and every sparse arm.

The bags of a run come from `aim1.train.datasets` (outer fold k: test fold k, inner
validation fold (k + 1) mod K, training on the other folds). What the model sees:

- A0 (regime `none`): every tile of each bag. With `mean`, the bag is given as its mean,
  which gives the same output (`aim1.train.aggregators`) and is read once.
- Primary regime: in each epoch, a new draw of the arm at the budget for each training bag
  (`datasets.train_draw`), with the side data of the bag (`aim1.select.side_data`). A4
  flags the training bags with the detector fit of the run's outer fold. The inner-validation bags are the stored draw
  `training.validation_draw` of the bag index store; they set the early stop and
  the threshold. The predictions use every stored draw of the arm (10 for a random arm).
- Secondary regime: no training. The A0 model of the same task, encoder, aggregator, fold,
  seed and configuration predicts every stored draw. The threshold is that of A0.

Training (`training`): AdamW with the learning rate and the weight decay
of the configuration `h<i>` (`training.hparam_grid`), one bag for each step, bags in a new
seeded order in each epoch, the class-weighted cross-entropy (`training.class_weights`),
at most `training.max_epochs` epochs. The early stop watches the class-weighted
inner-validation loss; the run keeps the model of the epoch with the lowest loss and
stops after `training.early_stopping.patience` epochs without a lower loss.

The seeds: the model weights and dropout come from the key
train_init|-|<run key>|...|seed_index, the bag order of each epoch from
train_order|-|<run key>|...|epoch|seed_index, and the training draws from
train_bag|cohort|bag|grid|arm|budget|-|epoch|seed_index, so that every task sees the same
draws of a bag.

Outputs of a run:

- `paths.outputs.predictions`/<run key>.parquet: one row for each predicted bag and draw,
  with `y_true` = NA for a test bag without a label, and a provenance file.
- For a binary task, `threshold_val`: the Youden threshold of the score of class 1 on the
  inner-validation bags.
- `paths.outputs.runs`/models/<run key>.pt for the arms in `training.save_models`.
- `paths.outputs.runs`/attention/<run key>/<cohort>.npy for the runs of `training.attention`:
  the raw attention score of every tile of every bag of the task (training, validation
  and test, with or without a label), at its row of the packed cache; NaN for a row in no bag.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from aim1 import seeds
from aim1.analysis.metrics import youden_threshold
from aim1.versions import git_commit
from aim1.provenance import provenance_path, write_provenance
from aim1.select.make_bags import FIT_PREFIX
from aim1.select.side_data import arm_side, read_side
from aim1.train.aggregators import build
from aim1.train.datasets import (TaskBag, embed, grid_of, load_task, n_folds, stored_draws, task_splits,
                                 train_draw)
from aim1.train.registry import RunSpec

VAL_CACHE_BYTES = 4 * 2**30   # validation inputs up to this size stay in memory between epochs


class TaskData:
    """The bags, packed caches, bag means and stored draws that the runs of one process share."""

    def __init__(self, cfg, loader: Callable = load_task, bags_root: Path | None = None,
                 sides_root: Path | None = None):
        self.cfg, self.loader = cfg, loader
        self.bags_root = Path(bags_root) if bags_root else cfg.output("bags")
        self.sides_root = Path(sides_root) if sides_root else cfg.output("bag_sides")
        self._tasks, self._means, self._stored, self._sides = {}, {}, {}, {}

    def side(self, bag: TaskBag) -> dict[str, np.ndarray]:
        """The side data of a bag (`aim1.select.side_data`)."""
        key = (bag.cohort, bag.name)
        if key not in self._sides:
            self._sides[key] = read_side(self.sides_root / bag.cohort / f"{bag.name}.npz")
        return self._sides[key]

    def train_side(self, bag: TaskBag, grid: str, arm: str, budget: str, outer_fold: int) -> Callable[[int], dict]:
        """The side data of an arm for a training bag of a run: A4 uses the detector fit of
        the run's outer fold."""
        fit = f"{FIT_PREFIX[bag.cohort]}_{outer_fold}" if arm == "A4" else None
        k_max = int(self.cfg["selection"]["a3"]["k_max"])
        return lambda b: arm_side(self.side(bag), bag.cohort, bag.name, grid, arm, budget, b, fit, k_max)

    def task(self, task: str, encoder: str):
        if (task, encoder) not in self._tasks:
            self._tasks[(task, encoder)] = self.loader(self.cfg, task, encoder)
        return self._tasks[(task, encoder)]

    def mean(self, features, bag: TaskBag, encoder: str) -> np.ndarray:
        key = (encoder, bag.cohort, bag.name)
        if key not in self._means:
            self._means[key] = embed(features, bag).mean(0, keepdims=True)
        return self._means[key]

    def stored(self, grid: str, arm: str, budget: str, bags: list[TaskBag]) -> dict[tuple[str, str, int], np.ndarray]:
        """The stored draws of every bag of a task, by (cohort, bag, draw). The draws of a
        bag do not depend on the task, so the runs of other tasks share them."""
        out = {}
        for cohort in sorted({b.cohort for b in bags}):
            key = (cohort, grid, arm, budget)
            if key not in self._stored:
                path = self.bags_root / cohort / grid / arm / f"{budget}.parquet"
                self._stored[key] = stored_draws(path, [b for b in bags if b.cohort == cohort])
            out.update({(cohort, n, d): idx for (n, d), idx in self._stored[key].items()})
        return out


def class_weights(y: np.ndarray, n_classes: int, rule: str) -> np.ndarray:
    """`balanced`: n / (classes * n_c) on the training bags; `none`: all 1."""
    if rule == "none":
        return np.ones(n_classes)
    if rule != "balanced":
        raise ValueError(f"unknown class-weight rule {rule!r}")
    counts = np.bincount(np.asarray(y, dtype=int), minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"a class has no training bag: counts {counts.tolist()}")
    return len(y) / (n_classes * counts)


def bag_loss(logits: torch.Tensor, y: int, weights: torch.Tensor) -> torch.Tensor:
    """The class-weighted cross-entropy of one bag (its weight times its loss)."""
    return weights[y] * F.cross_entropy(logits[None], torch.tensor([y], device=logits.device))


def _tensor(x: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


@torch.no_grad()
def predict(model, inputs: list[np.ndarray], device) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """The class probabilities of each bag, and the raw attention of its tiles."""
    model.eval()
    probs, attention = [], []
    for x in inputs:
        logits, a = model(_tensor(x, device))
        probs.append(torch.softmax(logits, -1).float().cpu().numpy())
        attention.append(None if a is None else a.float().cpu().numpy())
    return np.stack(probs) if probs else np.empty((0, 0)), attention


@torch.no_grad()
def val_loss(model, inputs: list[np.ndarray], y: np.ndarray, weights: torch.Tensor, device) -> float:
    model.eval()
    total = sum(float(bag_loss(model(_tensor(x, device))[0], int(c), weights)) for x, c in zip(inputs, y))
    return total / float(weights.cpu().numpy()[np.asarray(y, dtype=int)].sum())


def fit(model, train_input: Callable[[int, int], np.ndarray], train_y: np.ndarray,
        val_inputs: Callable[[], list[np.ndarray]], val_y: np.ndarray, weights: np.ndarray,
        lr: float, weight_decay: float, max_epochs: int, patience: int, order_rng: Callable[[int], np.random.Generator],
        device) -> dict:
    """Train with early stopping on the class-weighted validation loss. `train_input(i, epoch)`
    gives the input of training bag i in an epoch. Returns the best model and its epoch."""
    model.to(device)
    w = torch.tensor(weights, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, state, losses, wait = float("inf"), -1, None, [], 0
    for epoch in range(max_epochs):
        model.train()
        for i in order_rng(epoch).permutation(len(train_y)):
            logits, _ = model(_tensor(train_input(int(i), epoch), device))
            loss = bag_loss(logits, int(train_y[i]), w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        losses.append(val_loss(model, val_inputs(), val_y, w, device))
        if losses[-1] < best:
            best, best_epoch, state, wait = losses[-1], epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return {"model": model, "best_epoch": best_epoch, "val_losses": losses}


def budget_fields(budget: str) -> tuple[str, float]:
    if budget == "all":
        return "all", 1.0
    if budget.startswith("f"):
        return "fraction", float(budget[1:])
    if budget.startswith("c"):
        return "count", float(budget[1:])
    raise ValueError(f"unknown budget {budget!r}")


def label_value(y: int | None, classes):
    return pd.NA if y is None else classes[y]


def _cached(make: Callable[[], list[np.ndarray]]) -> Callable[[], list[np.ndarray]]:
    """Keep the validation inputs in memory if they are small; otherwise read them again each epoch."""
    first = make()
    if sum(x.nbytes for x in first) <= VAL_CACHE_BYTES:
        return lambda: first
    return make


def run(spec: RunSpec, cfg, data: TaskData, pred_dir: Path, runs_dir: Path, device: str = "cpu",
        splits=("inner_val",)) -> dict:
    """Do one run and write its outputs. Returns a summary (best epoch, threshold, rows)."""
    t = cfg["training"]
    task = t["tasks"][spec.task]
    classes = list(task["classes"])
    grid = grid_of(cfg, spec.encoder)
    bags, features = data.task(spec.task, spec.encoder)
    parts = task_splits(bags, spec.outer_fold, n_folds(cfg, task["cohorts"]))
    dim = next(iter(features.values())).shape[1]
    hp = t["hparam_grid"][spec.hp_index]
    a0 = spec.arm == "A0"
    pooled = a0 and spec.aggregator == "mean"

    def full(b: TaskBag) -> np.ndarray:
        return data.mean(features, b, spec.encoder) if pooled else embed(features, b)

    stored = {} if a0 else data.stored(grid, spec.arm, spec.budget, bags)

    draws_by_bag: dict[tuple[str, str], list[int]] = {}
    for c, n, d in sorted(stored):
        draws_by_bag.setdefault((c, n), []).append(d)

    def draws_of(b: TaskBag) -> list[int]:
        return [0] if a0 else draws_by_bag[(b.cohort, b.name)]

    def test_input(b: TaskBag, d: int) -> np.ndarray:
        return full(b) if a0 else embed(features, b, stored[(b.cohort, b.name, d)])

    val_bags = parts["inner_val"]
    val_y = np.array([b.y for b in val_bags], dtype=int)
    vd = 0 if a0 else int(t["validation_draw"])
    val_inputs = _cached(lambda: [test_input(b, vd) for b in val_bags])

    torch.manual_seed(seeds.seed("train_init", bag=spec.key, seed_index=spec.seed) % 2**63)
    result = {"best_epoch": None, "val_losses": []}
    if spec.regime == "secondary":
        saved = torch.load(Path(runs_dir) / "models" / f"{spec.a0().key}.pt", map_location=device, weights_only=False)
        model = build(spec.aggregator, dim, len(classes), t["aggregators"][spec.aggregator]).to(device)
        model.load_state_dict(saved["state_dict"])
        threshold = saved["threshold_val"]
    else:
        train_bags = parts["train"]
        train_y = np.array([b.y for b in train_bags], dtype=int)
        if a0:
            def train_input(i, epoch):
                return full(train_bags[i])
        else:
            def train_input(i, epoch):
                b = train_bags[i]
                side = None if spec.arm == "A1" else data.train_side(b, grid, spec.arm, spec.budget, spec.outer_fold)
                return embed(features, b, train_draw(b, spec.arm, spec.budget, cfg["budgets"], grid, epoch, spec.seed,
                                                     side))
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
            ds = draws_of(b)
            inputs = [test_input(b, d) for d in ds]
            p, _ = predict(model, inputs, device)
            for d, x, prob in zip(ds, inputs, p):
                rows.append({"run_key": spec.key, "task": spec.task, "cohort": b.cohort, "encoder": spec.encoder,
                             "grid": grid, "aggregator": spec.aggregator, "arm": spec.arm, "hp": spec.hp,
                             "budget_kind": kind, "budget_value": value,
                             "n_tiles_used": b.n if a0 else len(stored[(b.cohort, b.name, d)]),
                             "regime": spec.regime, "outer_fold": spec.outer_fold, "split": split,
                             "seed": spec.seed, "draw": d, "patient_id": b.name, "y_true": label_value(b.y, classes),
                             **{f"score_{c}": float(prob[i]) for i, c in enumerate(classes)},
                             "threshold_val": threshold, "best_epoch": result["best_epoch"],
                             "git_commit": commit, "config_hash": cfg.sha256})
    frame = pd.DataFrame(rows)
    if len(classes) == 2 and len(frame):
        frame["y_true"] = frame["y_true"].astype("Int8")

    if spec.arm in t["save_models"] and spec.regime != "secondary":
        path = Path(runs_dir) / "models" / f"{spec.key}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "threshold_val": threshold, "best_epoch": result["best_epoch"],
                    "val_losses": result["val_losses"], "hp": hp, "classes": classes, "run_key": spec.key},
                   _tmp(path))
        os.replace(_tmp(path), path)

    att = t["attention"]
    if (spec.arm, spec.aggregator, spec.seed) == (att["arm"], att["aggregator"], int(att["seed"])):
        save_attention(model, bags, features, full, Path(runs_dir) / "attention" / spec.key, device)

    out = Path(pred_dir) / f"{spec.key}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(_tmp(out), index=False)
    os.replace(_tmp(out), out)
    write_provenance(out, inputs=run_inputs(cfg, spec, task["cohorts"], runs_dir), config_path=cfg.path,
                     extra={"step": "train_mil", "run": spec.key, "hp": hp, "best_epoch": result["best_epoch"],
                            "val_losses": result["val_losses"], "threshold_val": threshold, "splits": list(splits)})
    return {"best_epoch": result["best_epoch"], "threshold_val": threshold, "rows": len(frame)}


def _tmp(path: Path) -> Path:
    """A temporary name beside the output, with the same suffix (np.save adds .npy to any other)."""
    return path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")


def save_attention(model, bags: list[TaskBag], features: dict, full: Callable, out_dir: Path, device) -> None:
    """The raw attention of every tile of every bag, at its packed row."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for cohort in sorted({b.cohort for b in bags}):
        values = np.full(features[cohort].shape[0], np.nan, dtype=np.float32)
        for b in (b for b in bags if b.cohort == cohort):
            _, (a,) = predict(model, [full(b)], device)
            values[b.rows()] = a
        np.save(_tmp(out_dir / f"{cohort}.npy"), values)
        os.replace(_tmp(out_dir / f"{cohort}.npy"), out_dir / f"{cohort}.npy")


def run_inputs(cfg, spec: RunSpec, cohorts, runs_dir: Path) -> list[Path]:
    """The small inputs of a run, hashed in its provenance file (the packed caches and the bag
    store are recorded by the provenance files of their indexes and directories)."""
    inputs = []
    for c in cohorts:
        lt = cfg["training"]["label_tables"][c]
        inputs += [cfg.output("labels") / lt["file"], cfg.output("bags") / c / "bags.tsv",
                   cfg.output("packed") / c / f"{spec.encoder}_index.tsv",
                   provenance_path(cfg.output("packed") / c / f"{spec.encoder}.npy")]
        if spec.arm != "A0":
            inputs.append(provenance_path(cfg.output("bags") / c))
        if spec.regime == "primary" and spec.arm != "A1":
            inputs.append(provenance_path(cfg.output("bag_sides") / c))
    if spec.regime == "secondary":
        inputs.append(Path(runs_dir) / "models" / f"{spec.a0().key}.pt")
    return list(dict.fromkeys(inputs))
