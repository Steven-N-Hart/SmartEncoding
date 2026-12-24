"""The final models for the external cohorts. The module reuses the trainer of `aim1.train.train_mil` and the
selection code of `aim1.select.arms`.

Run from the root of the repository, after `source configs/env.sh`. Three commands, in this order:

    uv run python -m aim1.train.final_models lists --out $W/run_lists/v1/final_models
    uv run python -m aim1.train.final_models detector
    nohup uv run python -m aim1.train.final_models train --runs $W/run_lists/v1/final_models_final.tsv \\
        --worker 0 --workers 8 --gpu 0 > $D/logs/final_models_worker0.log 2>&1 &

The cells are the external matrix for each task that an external cohort scores (`analysis.external_tasks`),
at e*_t with its aggregator (`e_star.tsv`): A0, A1 at every budget, and A4, A5 and A7 at every budget,
in the primary regime. A0 has the seeds of `seeds.training_seeds.a0`, the
A1 cell at 10 % those of `tier1`, the other sparse cells those of `other_sparse`. Each seed has its own
final model. The EAGLE comparison also needs the A0 model with Virchow2 and its chosen
aggregator (`aggregator_choice.tsv`), with the seeds of `eagle`, when Virchow2 is not e*_t.

A final model trains on every labelled bag of TCGA-BRCA, so it has no inner-validation group:

- Its configuration is the one with the best pooled inner-validation metric of the seed-0 A0 search
  over all outer folds (ties: the first), for its task, encoder and aggregator (`pooled_hp`).
- It trains for the median best epoch of the seed-0 development models of its cell at that
  configuration, one for each outer fold, and takes the median of their inner-validation thresholds
  (`final_rule`). A best epoch e is the model after epoch e, so the final model trains e + 1 epochs.
  For A0 these models are runs of the A0 search. A sparse cell runs each fold at the configuration that
  the A0 search chose for that fold, so the folds whose choice is not the pooled configuration need a
  new seed-0 development fit at it. `lists` writes these fits as a run list for `aim1.train.runner`
  (`<out>_dev.tsv`), and the final models as `<out>_final.tsv`.
- The training follows `aim1.train.train_mil.fit`: AdamW, one bag for each step, the class-weighted
  loss with balanced weights on the training bags, the order of `train_order` and the initial weights
  of `train_init`, with the final key. A sparse arm draws a new training bag in each epoch with the
  seed rule of the trainer (`datasets.train_draw`).
- A4 takes the flags of the final detector fit, which saw every annotated slide. The side data
  of TCGA-BRCA holds only the flags of the fold fits, so `detector` scores the packed CTransPath-CHIEF
  cache of TCGA-BRCA with the final fit (`aim1.detector.score.tumor_probability`), and a tile is flagged
  when its probability is at least the threshold of the final fit (`fits.tsv`), as `select.side_data` does.

`train` saves every final model, its threshold and its rule in `paths.outputs.final_models`/models/<key>.pt,
and a record in .../records/<key>.json. A complete model is skipped, and an existing model is never
overwritten. The workers are those of `aim1.train.runner` (`registry.worker_of`). The module
stops if the code has changes that are not committed.

An EAGLE head (arm `EAGLE`) is a final model too: it reads the EAGLE embedding of each bag of TCGA-BRCA
(`aim1.train.eagle_heads.EagleData`) in place of the tiles, and `aim1.train.eagle_final` writes its lists.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import socket
import statistics
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds as seed_rule
from aim1.analysis.bootstrap import unit_metrics
from aim1.analysis.select_a0 import read_inner_val_cell
from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty, write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import TaskBag, grid_of, n_folds
from aim1.train.eagle_heads import EagleData
from aim1.train.registry import RunSpec, now, read_record, worker_of, write_runs
from aim1.train.runs import best_hp

FINAL_FIT = "final"
SPARSE_ARMS = ("A1", "A4", "A5", "A7")
WHOLE_BAG_ARMS = ("A0", "EAGLE")   # read the whole bag: every tile, or the EAGLE embedding of each slide
_STATE: dict = {}


@dataclass(frozen=True)
class FinalSpec:
    task: str
    encoder: str
    aggregator: str
    arm: str
    budget: str
    seed: int
    hp: str

    @property
    def key(self) -> str:
        return "__".join([self.task, self.encoder, self.aggregator, self.arm, self.budget, "final",
                          f"seed{self.seed}", self.hp])

    @property
    def hp_index(self) -> int:
        return int(self.hp[1:])


def read_finals(path) -> list[FinalSpec]:
    t = pd.read_csv(path, sep="\t", dtype=str)
    return [FinalSpec(r.task, r.encoder, r.aggregator, r.arm, r.budget, int(r.seed), r.hp) for r in t.itertuples()]


def write_finals(specs: list[FinalSpec], path) -> None:
    pd.DataFrame([asdict(s) for s in specs]).to_csv(path, sep="\t", index=False)


def pooled_hp(cfg, pred_dir: Path, task: str, encoder: str, aggregator: str) -> tuple[str, list[float]]:
    """The configuration with the best pooled inner-validation metric of the seed-0 A0 search over all
    outer folds (ties: the first), and the metric of each configuration."""
    classes = cfg["training"]["tasks"][task]["classes"]
    folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
    scores = []
    for h in range(len(cfg["training"]["hparam_grid"])):
        keys = [RunSpec(task, encoder, aggregator, "A0", "all", "none", f, 0, f"h{h}").key for f in folds]
        cell = read_inner_val_cell(pred_dir, keys, classes)
        scores.append(float(unit_metrics(cell, np.ones(len(cell.patients)))[0][0]))
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return f"h{best}", scores


def external_cells(cfg, e_star: pd.DataFrame, choice: pd.DataFrame, budgets) -> list[tuple]:
    """(task, encoder, aggregator, arm, budget, seeds) of each final cell."""
    s = cfg["seeds"]["training_seeds"]
    p = cfg["analysis"]["primary"]
    primary_budget = seed_rule.budget(fraction=float(p["fraction"]))
    star = e_star.set_index("task")
    agg_of = choice.set_index(["task", "encoder"])["aggregator"]
    tasks = sorted({t for ts in cfg["analysis"]["external_tasks"].values() for t in ts}, key=lambda t: int(t[1:]))
    cells = []
    for t in tasks:
        enc, agg = star.loc[t, "encoder"], star.loc[t, "aggregator"]
        cells.append((t, enc, agg, "A0", "all", list(range(int(s["a0"])))))
        for arm in SPARSE_ARMS:
            for b in budgets:
                n = s["tier1"] if (arm, b) == (p["arm"], primary_budget) else s["other_sparse"]
                cells.append((t, enc, agg, arm, b, list(range(int(n)))))
        if enc != "virchow2":
            cells.append((t, "virchow2", agg_of[(t, "virchow2")], "A0", "all", list(range(int(s["eagle"])))))
    return cells


def dev_spec(task: str, encoder: str, aggregator: str, arm: str, budget: str, fold: int, hp: str) -> RunSpec:
    """The seed-0 development run of a cell in one outer fold at a configuration."""
    if arm == "A0":
        return RunSpec(task, encoder, aggregator, "A0", "all", "none", fold, 0, hp)
    return RunSpec(task, encoder, aggregator, arm, budget, "primary", fold, 0, hp)


def make_lists(cfg, e_star: pd.DataFrame, choice: pd.DataFrame, budgets, pred_dir: Path):
    """The new seed-0 development runs, the final models, and the pooled configuration of each cell."""
    cells = external_cells(cfg, e_star, choice, budgets)
    hps, dev, finals = {}, [], []
    for task, enc, agg, arm, budget, seeds in cells:
        if (task, enc, agg) not in hps:
            folds = range(n_folds(cfg, cfg["training"]["tasks"][task]["cohorts"]))
            h, scores = pooled_hp(cfg, pred_dir, task, enc, agg)
            hps[(task, enc, agg)] = {"hp": h, "scores": scores,
                                     "fold_hp": {f: best_hp(pred_dir, cfg, task, enc, agg, f) for f in folds}}
        h = hps[(task, enc, agg)]["hp"]
        if arm != "A0":
            dev += [dev_spec(task, enc, agg, arm, budget, f, h)
                    for f, fh in hps[(task, enc, agg)]["fold_hp"].items() if fh != h]
        finals += [FinalSpec(task, enc, agg, arm, budget, s, h) for s in seeds]
    table = pd.DataFrame([{"task": t, "encoder": e, "aggregator": a, "hp": v["hp"],
                           "scores": ";".join(f"{x:.6f}" for x in v["scores"]),
                           "fold_hp": ";".join(f"{f}:{fh}" for f, fh in v["fold_hp"].items())}
                          for (t, e, a), v in hps.items()])
    return dev, finals, table


def final_rule(cfg, runs_dir: Path, spec: FinalSpec) -> dict:
    """The epochs and the threshold of a final model from the seed-0 development records of its cell."""
    folds = range(n_folds(cfg, cfg["training"]["tasks"][spec.task]["cohorts"]))
    keys = [dev_spec(spec.task, spec.encoder, spec.aggregator, spec.arm, spec.budget, f, spec.hp).key for f in folds]
    records = [read_record(runs_dir, k) for k in keys]
    missing = [k for k, r in zip(keys, records) if r is None or r["status"] != "complete"]
    if missing:
        raise FileNotFoundError(f"{spec.key}: the development runs {missing} are not complete")
    epochs = [int(r["best_epoch"]) for r in records]
    thresholds = [float(r["threshold_val"]) if r["threshold_val"] is not None else float("nan") for r in records]
    return {"best_epoch": statistics.median_low(epochs), "threshold_val": float(np.median(thresholds)),
            "dev_keys": keys, "dev_best_epochs": epochs, "dev_thresholds": thresholds}


def final_flags(scores: np.ndarray, rows: dict[str, tuple[int, int]], slides, threshold: float) -> np.ndarray:
    """The flags of the final detector fit for the G256l tiles of a bag, in bag order (as `select.side_data`)."""
    return np.concatenate([scores[a:b] for a, b in (rows[s] for s in slides)]) >= threshold


def train_final(spec: FinalSpec, cfg, data, rule: dict, flags=None, device: str = "cpu"):
    """Train one final model on every labelled bag of the task. `flags(bag)` gives the final-fit flags (A4)."""
    import torch

    from aim1.select.side_data import arm_side
    from aim1.select.make_bags import inherit
    from aim1.train.aggregators import build
    from aim1.train.datasets import embed, train_draw
    from aim1.train.train_mil import _tensor, bag_loss, class_weights

    t = cfg["training"]
    classes = list(t["tasks"][spec.task]["classes"])
    grid = grid_of(cfg, spec.encoder)
    bags, features = data.task(spec.task, spec.encoder)
    train_bags = [b for b in bags if b.y is not None]
    train_y = np.array([b.y for b in train_bags], dtype=int)
    dim = next(iter(features.values())).shape[1]
    hp = t["hparam_grid"][spec.hp_index]
    k_max = int(cfg["selection"]["a3"]["k_max"])

    def side(b: TaskBag):
        if spec.arm == "A4":
            own = data.side(b)
            return lambda n: {"flagged": inherit(flags(b, own["slides"]), own[f"{grid}.p_low"], False).astype(bool)}
        return lambda n: arm_side(data.side(b), b.cohort, b.name, grid, spec.arm, spec.budget, n, None, k_max)

    def train_input(i: int, epoch: int) -> np.ndarray:
        b = train_bags[i]
        if spec.arm in WHOLE_BAG_ARMS:
            return data.mean(features, b, spec.encoder) if spec.aggregator == "mean" else embed(features, b)
        draw = train_draw(b, spec.arm, spec.budget, cfg["budgets"], grid, epoch, spec.seed,
                          None if spec.arm == "A1" else side(b))
        return embed(features, b, draw)

    torch.manual_seed(seed_rule.seed("train_init", bag=spec.key, seed_index=spec.seed) % 2**63)
    model = build(spec.aggregator, dim, len(classes), t["aggregators"][spec.aggregator]).to(device)
    w = torch.tensor(class_weights(train_y, len(classes), t["class_weights"]), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    for epoch in range(int(rule["best_epoch"]) + 1):
        model.train()
        order = seed_rule.rng("train_order", bag=spec.key, epoch=epoch, seed_index=spec.seed)
        for i in order.permutation(len(train_y)):
            logits, _ = model(_tensor(train_input(int(i), epoch), device))
            loss = bag_loss(logits, int(train_y[i]), w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model, {"n_train": len(train_bags), "hp": hp, "classes": classes}


def score_detector(cfg) -> Path:
    """The final-fit tumor probability of every row of the packed CTransPath-CHIEF cache of TCGA-BRCA."""
    from aim1.detector.score import load_model, tumor_probability

    det, packed = cfg.output("detector"), cfg.output("packed")
    out = check_output(cfg, cfg.output("final_models") / "detector" / "tcga_brca" / f"{FINAL_FIT}.npy")
    fits = pd.read_csv(det / "fits.tsv", sep="\t").set_index("fit")
    p = tumor_probability(np.load(packed / "tcga_brca" / "ctranspath.npy", mmap_mode="r"),
                          load_model(det / "fits" / f"{FINAL_FIT}.npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, p)
    threshold = float(fits.at[FINAL_FIT, "threshold"])
    write_provenance(out, inputs=[det / "fits" / f"{FINAL_FIT}.npz", det / "fits.tsv",
                                  packed / "tcga_brca" / "ctranspath_index.tsv"], config_path=cfg.path,
                     extra={"step": "final_models", "cohort": "tcga_brca", "fit": FINAL_FIT, "threshold": threshold})
    print(f"tcga_brca {FINAL_FIT}: {len(p)} tiles, {np.mean(p >= threshold):.3f} flagged; wrote {out}")
    return out


def _flags_for(cfg):
    """flags(bag, slides) from the final-fit scores of TCGA-BRCA (`score_detector`)."""
    scores = np.load(cfg.output("final_models") / "detector" / "tcga_brca" / f"{FINAL_FIT}.npy", mmap_mode="r")
    index = pd.read_csv(cfg.output("packed") / "tcga_brca" / "ctranspath_index.tsv", sep="\t")
    rows = {r.slide: (int(r.start), int(r.stop)) for r in index.itertuples()}
    threshold = float(pd.read_csv(cfg.output("detector") / "fits.tsv", sep="\t").set_index("fit").at[FINAL_FIT, "threshold"])

    def flags(bag: TaskBag, slides) -> np.ndarray:
        if bag.cohort != "tcga_brca":
            raise ValueError(f"{bag.cohort}: the final models train on TCGA-BRCA only")
        return final_flags(scores, rows, [str(s) for s in slides], threshold)
    return flags


def model_path(cfg, spec: FinalSpec) -> Path:
    return cfg.output("final_models") / "models" / f"{spec.key}.pt"


def record_path(cfg, spec: FinalSpec) -> Path:
    return cfg.output("final_models") / "records" / f"{spec.key}.json"


def _write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, path)


def _init(state: dict) -> None:
    import torch

    from aim1.train.train_mil import TaskData

    _STATE.update(state)
    torch.set_num_threads(state["threads"])
    _STATE["cfg"] = load_config()
    _STATE["data"] = TaskData(_STATE["cfg"])
    _STATE["flags"] = None


def _data_of(spec: FinalSpec):
    """The data of a final model: the tile caches, or the EAGLE embeddings of TCGA-BRCA for an EAGLE head."""
    if spec.arm != "EAGLE":
        return _STATE["data"]
    if "eagle" not in _STATE:
        _STATE["eagle"] = EagleData(_STATE["cfg"])
    return _STATE["eagle"]


def _one(spec: FinalSpec) -> tuple[str, str, str]:
    import torch

    s, cfg = _STATE, _STATE["cfg"]
    record = {"run_key": spec.key, **asdict(spec), "status": "running", "config_hash": cfg.sha256,
              "git_commit": s["commit"], "start": now(), "end": None, "host": socket.gethostname(),
              "device": s["device"], "gpu": s["gpu_name"], "error": None}
    _write_json(record_path(cfg, spec), record)
    try:
        rule = final_rule(cfg, cfg.output("runs"), spec)
        if spec.arm == "A4" and s["flags"] is None:
            s["flags"] = _flags_for(cfg)
        model, info = train_final(spec, cfg, _data_of(spec), rule, s["flags"], s["device"])
        path = model_path(cfg, spec)
        if path.exists():
            raise FileExistsError(f"{path} exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save({"state_dict": model.state_dict(), "threshold_val": rule["threshold_val"],
                    "best_epoch": rule["best_epoch"], "run_key": spec.key, **info,
                    **{k: rule[k] for k in ("dev_keys", "dev_best_epochs", "dev_thresholds")}}, tmp)
        os.replace(tmp, path)
        record.update(status="complete", end=now(), best_epoch=rule["best_epoch"], threshold_val=rule["threshold_val"],
                      dev_keys=rule["dev_keys"], n_train=info["n_train"])
        message = f"{rule['best_epoch'] + 1} epochs on {info['n_train']} bags, threshold {rule['threshold_val']:.4f}"
    except Exception:
        record.update(status="failed", end=now(), error=traceback.format_exc())
        message = traceback.format_exc().strip().splitlines()[-1]
    _write_json(record_path(cfg, spec), record)
    return spec.key, record["status"], message


def todo(cfg, specs: list[FinalSpec], worker: int, workers: int) -> tuple[list[FinalSpec], list[str]]:
    """The final models of this worker that are not complete, and the problems that stop the worker."""
    mine, problems = [], []
    for spec in specs:
        if worker_of(spec.key, workers) != worker:
            continue
        rec = record_path(cfg, spec)
        done = rec.is_file() and json.loads(rec.read_text())["status"] == "complete"
        if done:
            continue
        if model_path(cfg, spec).exists():
            problems.append(f"{spec.key}: a model exists but the record is not complete; check it")
        else:
            mine.append(spec)
    return mine, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    lists = sub.add_parser("lists", help="write the new development runs and the final models")
    lists.add_argument("--out", required=True, help="the prefix of the new lists: <out>_dev.tsv, <out>_final.tsv, <out>_hp.tsv")
    lists.add_argument("--budgets", nargs="+", help="default: every budget (budgets)")
    sub.add_parser("detector", help="score TCGA-BRCA with the final detector fit (A4)")
    train = sub.add_parser("train", help="train the final models of one worker")
    train.add_argument("--runs", required=True, help="<out>_final.tsv of `lists`")
    train.add_argument("--worker", type=int, default=0)
    train.add_argument("--workers", type=int, default=1)
    train.add_argument("--gpu", type=int, help="the GPU of this worker (default: the CPU)")
    train.add_argument("--fits-per-gpu", type=int, help="default: training.fits_per_gpu")
    train.add_argument("--threads", type=int, default=4, help="CPU threads of each fit")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "detector":
        score_detector(cfg)
        return 0

    if args.command == "lists":
        paths = [cfg.output("a0") / "e_star.tsv", cfg.output("a0") / "aggregator_choice.tsv"]
        e_star, choice = (pd.read_csv(p, sep="\t") for p in paths)
        b = cfg["budgets"]
        budgets = args.budgets or ([seed_rule.budget(fraction=float(f)) for f in b["fractions"]]
                                   + [seed_rule.budget(count=int(c)) for c in b["counts"]])
        outs = [check_output(cfg, f"{args.out}_{name}.tsv") for name in ("dev", "final", "hp")]
        dev, finals, table = make_lists(cfg, e_star, choice, budgets, cfg.output("predictions"))
        write_runs(dev, outs[0])
        write_finals(finals, outs[1])
        table.to_csv(outs[2], sep="\t", index=False)
        for out in outs:
            write_provenance(out, inputs=paths, config_path=cfg.path,
                             extra={"step": "final_models", "dev_runs": len(dev), "final_models": len(finals)})
        print(f"{len(dev)} new development runs: {outs[0]}\n{len(finals)} final models: {outs[1]}\n"
              f"pooled configurations: {outs[2]}")
        return 0

    if not 0 <= args.worker < args.workers:
        parser.error("give 0 <= --worker < --workers")
    if git_dirty():
        parser.error("the code has changes that are not committed; commit them first")
    mine, problems = todo(cfg, read_finals(args.runs), args.worker, args.workers)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1
    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        import torch
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    k = args.fits_per_gpu or int(cfg["training"]["fits_per_gpu"])
    mine.sort(key=lambda r: (r.encoder, r.task, r.arm, r.budget, r.seed))
    print(f"worker {args.worker} of {args.workers}: {len(mine)} final models to train on {gpu_name} ({device}), "
          f"{k} at a time", flush=True)
    state = {"commit": git_commit(), "device": device, "gpu_name": gpu_name, "threads": args.threads}
    failed = 0
    with mp.get_context("spawn").Pool(k, initializer=_init, initargs=(state,)) as pool:
        for i, (key, status, message) in enumerate(pool.imap_unordered(_one, mine, chunksize=1), 1):
            failed += status != "complete"
            print(f"[{i}/{len(mine)}] {status} {key}: {message}", flush=True)
    print(f"worker {args.worker}: {len(mine) - failed} complete, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
