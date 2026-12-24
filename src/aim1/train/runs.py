"""The run lists of the runner (`aim1.train.runner`).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.train.runs --block slice --out <run list>        # a small fixed block
    uv run python -m aim1.train.runs --out <run list> --tasks all --encoders all \\
        --aggregators mean abmil --arms A0 --seeds 0 --hps all            # the A0 search at seed 0
    uv run python -m aim1.train.runs --out <run list> --tasks all --encoders all \\
        --aggregators mean abmil --arms A0 --seeds 0 1 2 3 4 --hps best   # the A0 seeds

The run list has one row for each combination of the arguments. A0 has the budget `all`
and the regime `none`; the other arms take `--budgets` and `--regimes`. `--folds all`
gives every outer fold of the task's fold map. A task and encoder without a packed cache
in a cohort of the task (Prov-GigaPath on CAMELYON) are left out.

`--hps all` gives every configuration of `training.hparam_grid`. `--hps best` gives, for
each task, encoder, aggregator and fold, the configuration with the best metric on the
inner-validation bags at seed 0 of A0 (ties: the first), from the
prediction store. A sparse arm uses the configuration that A0 selected for the same cell.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

from aim1.analysis.metrics import frame_metric
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import n_folds
from aim1.train.registry import RunSpec, write_runs

SLICE = {"tasks": ["T2"], "encoders": ["ctranspath"], "aggregators": ["mean", "abmil"], "folds": [1],
         "seeds": [0, 1], "hp": "h0", "budget": "f0.1000"}


def best_hp(pred_dir: Path, cfg, task: str, encoder: str, aggregator: str, fold: int) -> str:
    """The configuration of the best A0 inner-validation metric at seed 0 (ties: the first)."""
    classes = cfg["training"]["tasks"][task]["classes"]
    scores = []
    for i in range(len(cfg["training"]["hparam_grid"])):
        spec = RunSpec(task, encoder, aggregator, "A0", "all", "none", fold, 0, f"h{i}")
        path = pred_dir / f"{spec.key}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"the A0 search run {spec.key} has no predictions")
        frame = pd.read_parquet(path)
        scores.append(frame_metric(frame[frame["split"] == "inner_val"], classes))
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return f"h{best}"


def has_cache(cfg, task: str, encoder: str) -> bool:
    return all((cfg.output("packed") / c / f"{encoder}_index.tsv").is_file()
               for c in cfg["training"]["tasks"][task]["cohorts"])


def make_runs(cfg, tasks, encoders, aggregators, arms, budgets, regimes, folds, seeds, hps,
              pred_dir: Path | None = None) -> list[RunSpec]:
    t = cfg["training"]
    runs = []
    for task, encoder in itertools.product(tasks, encoders):
        if not has_cache(cfg, task, encoder):
            print(f"left out: {task} {encoder} (no packed cache)")
            continue
        fold_list = list(range(n_folds(cfg, t["tasks"][task]["cohorts"]))) if folds == "all" else folds
        for aggregator, arm, fold in itertools.product(aggregators, arms, fold_list):
            if hps == "all":
                hp_list = [f"h{i}" for i in range(len(t["hparam_grid"]))]
            elif hps == "best":
                hp_list = [best_hp(pred_dir, cfg, task, encoder, aggregator, fold)]
            else:
                hp_list = hps
            cells = [("all", "none")] if arm == "A0" else list(itertools.product(budgets, regimes))
            for (budget, regime), seed, hp in itertools.product(cells, seeds, hp_list):
                runs.append(RunSpec(task, encoder, aggregator, arm, budget, regime, int(fold), int(seed), hp))
    return runs


def slice_runs() -> list[RunSpec]:
    """The small fixed block: T2, CTransPath-CHIEF, outer fold 1; A0 with both aggregators; A1 at 10 % in both regimes; 2 seeds."""
    s = SLICE
    runs = []
    for task, encoder, aggregator, fold, seed in itertools.product(s["tasks"], s["encoders"], s["aggregators"],
                                                                   s["folds"], s["seeds"]):
        runs.append(RunSpec(task, encoder, aggregator, "A0", "all", "none", fold, seed, s["hp"]))
        for regime in ("primary", "secondary"):
            runs.append(RunSpec(task, encoder, aggregator, "A1", s["budget"], regime, fold, seed, s["hp"]))
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the new run list (TSV)")
    parser.add_argument("--block", choices=["slice"], help="a fixed block of runs")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--encoders", nargs="+", default=["all"])
    parser.add_argument("--aggregators", nargs="+", default=["mean", "abmil"], choices=["mean", "abmil"])
    parser.add_argument("--arms", nargs="+", default=["A0"])
    parser.add_argument("--budgets", nargs="+", default=["f0.1000"])
    parser.add_argument("--regimes", nargs="+", default=["primary"], choices=["primary", "secondary"])
    parser.add_argument("--folds", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--hps", nargs="+", default=["all"], help="all, best, or configurations h<i>")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    if args.block == "slice":
        runs = slice_runs()
    else:
        tasks = list(cfg["training"]["tasks"]) if args.tasks == ["all"] else args.tasks
        encoders = list(cfg["cache_audit"]["embedding_dim"]) if args.encoders == ["all"] else args.encoders
        folds = "all" if args.folds == ["all"] else [int(f) for f in args.folds]
        hps = args.hps[0] if args.hps in (["all"], ["best"]) else args.hps
        runs = make_runs(cfg, tasks, encoders, args.aggregators, args.arms, args.budgets, args.regimes, folds,
                         args.seeds, hps, cfg.output("predictions"))
    write_runs(runs, out)
    write_provenance(out, config_path=cfg.path, extra={"step": "run_list", "runs": len(runs), "args": vars(args)})
    print(f"{len(runs)} runs: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
