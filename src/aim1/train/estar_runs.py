"""The run lists at e*_t, the encoder that was best for each task on validation.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.train.estar_runs --out $W/run_lists/v1/estar_a1.tsv \\
        --arms A1 --budgets f0.1000 --regimes primary          # A1 at 10 % at e*_t

For each trained task of `e_star.tsv` (default `paths.outputs.a0`/e_star.tsv), it lists
the runs of the arms, budgets and regimes at e*_t with the aggregator that was chosen for it, for
each outer fold and seed, with the configuration that the A0 search selected for the cell. With
`--e-star $W/a0/v1/aggregator_choice.tsv`, it lists every task and encoder with its chosen
aggregator instead: the two tables have the same columns. It
uses `aim1.train.runs.make_runs`, so a run here has the same key as the same run made there. The
retrieval tasks (aggregator `none`) have no fits and are left out. The seeds are
`seeds.training_seeds.tier1` unless `--seeds` gives others.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.train.registry import RunSpec, write_runs
from aim1.train.runs import make_runs


def estar_runs(cfg, e_star: pd.DataFrame, arms, budgets, regimes, seeds, pred_dir: Path, tasks=None) -> list[RunSpec]:
    """The runs of these arms at e*_t and the chosen aggregator of each trained task."""
    runs = []
    for r in e_star.itertuples(index=False):
        if r.aggregator == "none" or r.task not in cfg["training"]["tasks"] or (tasks and r.task not in tasks):
            continue
        runs += make_runs(cfg, [r.task], [r.encoder], [r.aggregator], arms, budgets, regimes, "all", seeds,
                          "best", pred_dir)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the new run list (TSV)")
    parser.add_argument("--e-star", help="default: paths.outputs.a0/e_star.tsv; aggregator_choice.tsv for every encoder")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--budgets", nargs="+", default=["f0.1000"])
    parser.add_argument("--regimes", nargs="+", default=["primary"], choices=["primary", "secondary"])
    parser.add_argument("--seeds", nargs="+", type=int, help="default: seeds.training_seeds.tier1")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.e_star) if args.e_star else cfg.output("a0") / "e_star.tsv"
    seeds = args.seeds or list(range(int(cfg["seeds"]["training_seeds"]["tier1"])))
    runs = estar_runs(cfg, pd.read_csv(path, sep="\t"), args.arms, args.budgets, args.regimes, seeds,
                      cfg.output("predictions"), None if args.tasks == ["all"] else args.tasks)
    write_runs(runs, out)
    write_provenance(out, inputs=[path], config_path=cfg.path,
                     extra={"step": "estar_runs", "runs": len(runs), "args": vars(args), "seeds": seeds})
    print(f"{len(runs)} runs: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
