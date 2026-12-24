"""The runner. It does the runs of a run list that belong to one worker, several at
a time on one GPU, and skips the runs that are complete.

Run from the root of the repository, after `source configs/env.sh`. One worker for each
GPU; worker 0 of eight workers:

    nohup uv run python -m aim1.train.runner --runs <run list> --worker 0 --workers 8 --gpu 0 \\
        > $D/logs/<block>_worker0.log 2>&1 &

`aim1.train.runs` writes the run lists. A worker takes the runs whose key hash modulo
`--workers` is `--worker` (`registry.worker_of`), and runs `training.fits_per_gpu` of them
at a time. `--splits` gives the splits to predict: `inner_val` by default; add `outer_test`
for the result runs. Each run writes its own record (`aim1.train.registry`). A run is
skipped when its record is `complete` and has the requested splits. A run with a complete
record but fewer splits, or with a prediction file but no complete record, stops with an
error: its outputs are not overwritten.

A secondary-regime run needs the A0 model of its cell, so run the A0 block first.
The runner stops if the code has changes that are not committed, unless `--allow-dirty`
(only for tests that make no results).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty
from aim1.train.registry import RunSpec, new_record, now, read_record, read_runs, worker_of, write_record

SPLIT_NAMES = ("inner_val", "outer_test")
_STATE: dict = {}


def todo(runs: list[RunSpec], worker: int, workers: int, runs_dir: Path, pred_dir: Path,
         splits) -> tuple[list[RunSpec], list[str]]:
    """The runs of this worker that are not complete, and the problems that stop the worker."""
    mine, problems = [], []
    for r in runs:
        if worker_of(r.key, workers) != worker:
            continue
        rec = read_record(runs_dir, r.key)
        done = rec is not None and rec["status"] == "complete"
        if done and set(splits) <= set(rec["splits"]):
            continue
        if done:
            problems.append(f"{r.key}: complete with the splits {rec['splits']}; write a new version for {list(splits)}")
        elif (pred_dir / f"{r.key}.parquet").exists():
            problems.append(f"{r.key}: a prediction file exists but the record is not complete; check it")
        else:
            mine.append(r)
    return mine, problems


def _init(state: dict) -> None:
    import torch

    from aim1.train.train_mil import TaskData

    _STATE.update(state)
    torch.set_num_threads(state["threads"])
    _STATE["cfg"] = load_config()
    _STATE["data"] = TaskData(_STATE["cfg"])


def _one(spec: RunSpec) -> tuple[str, str, str]:
    from aim1.train.train_mil import run

    s, cfg = _STATE, _STATE["cfg"]
    record = new_record(spec, cfg.sha256, s["commit"], s["device"], s["gpu_name"], s["splits"])
    write_record(s["runs_dir"], record)
    try:
        summary = run(spec, cfg, s["data"], s["pred_dir"], s["runs_dir"], s["device"], s["splits"])
        record.update(status="complete", end=now(), **summary)
        message = f"best epoch {summary['best_epoch']}, {summary['rows']} rows"
    except Exception:
        record.update(status="failed", end=now(), error=traceback.format_exc())
        message = traceback.format_exc().strip().splitlines()[-1]
    write_record(s["runs_dir"], record)
    return spec.key, record["status"], message


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="the run list (aim1.train.runs)")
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
        parser.error("the code has changes that are not committed; commit them first")
    cfg = load_config()
    runs_dir, pred_dir = cfg.output("runs"), cfg.output("predictions")
    runs = read_runs(args.runs)
    mine, problems = todo(runs, args.worker, args.workers, runs_dir, pred_dir, args.splits)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1

    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        import torch
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    k = args.fits_per_gpu or int(cfg["training"]["fits_per_gpu"])
    mine.sort(key=lambda r: (r.encoder, r.task, r.arm, r.budget, r.aggregator, r.outer_fold, r.seed, r.hp))
    print(f"worker {args.worker} of {args.workers}: {len(mine)} runs to do on {gpu_name} ({device}), "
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
