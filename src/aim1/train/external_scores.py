"""Score the final models (`aim1.train.final_models`) on the external cohorts, one time. The module reuses the trainer
of `aim1.train.train_mil` and the selection code of `aim1.select.arms`.

Run from the root of the repository, after `source configs/env.sh`. Two commands:

    uv run python -m aim1.train.external_scores lists --finals $W/run_lists/v1/final_models_final.tsv \\
        --cohorts bcnb cptac_brca --out $W/run_lists/v1/external_scores_bcnb_cptac_brca.tsv
    nohup uv run python -m aim1.train.external_scores score --runs $W/run_lists/v1/external_scores_bcnb_cptac_brca.tsv \\
        --worker 0 --workers 8 --gpu 0 > $D/logs/external_scores_worker0.log 2>&1 &

A run scores one final model on one external cohort, for the tasks of `analysis.external_tasks` of the cohort. The model is
applied as it is saved, with its threshold (`paths.outputs.final_models`/models/<key>.pt); nothing is trained or tuned:

- A0 reads every tile of each bag.
- A1, A4, A5 and A7 read the stored test bags of the cohort (`paths.outputs.bags`/<cohort>/<grid>/<arm>/<budget>.parquet):
  every draw of the bag (10 for A1 and A4, one for A5 and A7). A4 uses the final detector fit, as the final models do.

The bags are those of the bag store of the cohort (`bags.tsv`): BCNB has the official test split only, and CPTAC-BRCA the
labeled patients (`aim1.select.make_bags_external`). The labels are `external_scores.label_tables`. Each cohort is scored
once: a prediction file is never overwritten, and a record of each run keeps the date, the commit and the host. The module
stops if the code has changes that are not committed.

Outputs, in `paths.outputs.final_models`/external/:

- `predictions/<run key>.parquet`: the rows of the prediction store (`aim1.train.train_mil`) with `split = external`,
  `outer_fold = -1` and the threshold of the final model, and a provenance file. The run key is the key of the final model and
  the cohort: `<final key>__<cohort>`.
- `records/<run key>.json`: the status of the run.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import socket
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import git_dirty, write_provenance
from aim1.qc.inputs import check_output
from aim1.train.datasets import TaskBag, build_bags, embed, grid_of
from aim1.train.final_models import FinalSpec, model_path, read_finals
from aim1.train.registry import now, worker_of

NO_FOLD = -1
_STATE: dict = {}


@dataclass(frozen=True)
class ScoreSpec:
    cohort: str
    final: FinalSpec

    @property
    def key(self) -> str:
        return f"{self.final.key}__{self.cohort}"


def external_dir(cfg) -> Path:
    return cfg.output("final_models") / "external"


def prediction_path(cfg, spec: ScoreSpec) -> Path:
    return external_dir(cfg) / "predictions" / f"{spec.key}.parquet"


def record_path(cfg, spec: ScoreSpec) -> Path:
    return external_dir(cfg) / "records" / f"{spec.key}.json"


def score_specs(cfg, finals: list[FinalSpec], cohorts) -> list[ScoreSpec]:
    """One run for each final model of a task that a cohort scores (`analysis.external_tasks`)."""
    tasks = cfg["analysis"]["external_tasks"]
    unknown = [c for c in cohorts if c not in tasks]
    if unknown:
        raise ValueError(f"no external tasks for {unknown}; `analysis.external_tasks` lists {sorted(tasks)}")
    return [ScoreSpec(c, f) for c in cohorts for f in finals if f.task in tasks[c]]


def write_scores(specs: list[ScoreSpec], path) -> None:
    pd.DataFrame([{"cohort": s.cohort, **asdict(s.final)} for s in specs]).to_csv(path, sep="\t", index=False)


def duplicate_keys(specs: list[ScoreSpec]) -> list[str]:
    """The run keys that occur more than once in a run list, in order of first repeat."""
    seen, repeated = set(), []
    for spec in specs:
        if spec.key in seen and spec.key not in repeated:
            repeated.append(spec.key)
        seen.add(spec.key)
    return repeated


def read_scores(path) -> list[ScoreSpec]:
    t = pd.read_csv(path, sep="\t", dtype=str)
    specs = [ScoreSpec(r.cohort, FinalSpec(r.task, r.encoder, r.aggregator, r.arm, r.budget, int(r.seed), r.hp))
             for r in t.itertuples()]
    if repeated := duplicate_keys(specs):
        raise ValueError(f"{path}: the run key occurs more than once ({len(repeated)}): {repeated[0]}")
    return specs


def label_file(cfg, cohort: str) -> Path:
    return cfg.output("labels") / cfg["external_scores"]["label_tables"][cohort]["file"]


def load_external(cfg, cohort: str, task: str, encoder: str) -> tuple[list[TaskBag], dict[str, np.ndarray]]:
    """The bags of an external cohort for a task and an encoder, and its packed cache (a memory map)."""
    spec = cfg["training"]["tasks"][task]
    lt = cfg["external_scores"]["label_tables"][cohort]
    labels = pd.read_parquet(cfg.output("labels") / lt["file"])
    if "cohort" in labels.columns:
        labels = labels[labels["cohort"] == cohort]
    labels = dict(zip(labels[lt["key"]].astype(str), labels[task]))
    packed = cfg.output("packed") / cohort
    index = pd.read_csv(packed / f"{encoder}_index.tsv", sep="\t", dtype={"slide": str})
    table = pd.read_csv(cfg.output("bags") / cohort / "bags.tsv", sep="\t", dtype={"bag": str, "slide": str})
    bags = build_bags(table, index, labels, spec["classes"], cohort, grid_of(cfg, encoder))
    return bags, {cohort: np.load(packed / f"{encoder}.npy", mmap_mode="r")}


def score_final(spec: ScoreSpec, cfg, data, device: str = "cpu") -> tuple[pd.DataFrame, dict]:
    """The predictions of one final model on one external cohort, and the saved model's threshold and epochs."""
    import torch

    from aim1.train.aggregators import build
    from aim1.train.train_mil import budget_fields, label_value, predict

    f = spec.final
    if f.arm == "EAGLE":
        raise ValueError(f"{f.key} is an EAGLE head: score it with `python -m aim1.train.eagle_final score`")
    t = cfg["training"]
    classes = list(t["tasks"][f.task]["classes"])
    grid = grid_of(cfg, f.encoder)
    bags, features = data.task(f.task, f.encoder)
    saved = torch.load(model_path(cfg, f), map_location=device, weights_only=False)
    if list(saved["classes"]) != classes:
        raise ValueError(f"{f.key}: the model has classes {saved['classes']}, the task {classes}")
    dim = next(iter(features.values())).shape[1]
    model = build(f.aggregator, dim, len(classes), t["aggregators"][f.aggregator]).to(device)
    model.load_state_dict(saved["state_dict"])
    threshold = float(saved["threshold_val"])
    a0 = f.arm == "A0"
    stored = {} if a0 else data.stored(grid, f.arm, f.budget, bags)
    draws_by_bag: dict[tuple[str, str], list[int]] = {}
    for c, n, d in sorted(stored):
        draws_by_bag.setdefault((c, n), []).append(d)
    kind, value = budget_fields(f.budget)
    regime = "none" if a0 else "primary"
    commit = git_commit()
    rows = []
    for b in bags:
        ds = [0] if a0 else draws_by_bag[(b.cohort, b.name)]
        if a0:
            inputs = [data.mean(features, b, f.encoder) if f.aggregator == "mean" else embed(features, b)]
        else:
            inputs = [embed(features, b, stored[(b.cohort, b.name, d)]) for d in ds]
        probs, _ = predict(model, inputs, device)
        for d, prob in zip(ds, probs):
            rows.append({"run_key": spec.key, "task": f.task, "cohort": b.cohort, "encoder": f.encoder, "grid": grid,
                         "aggregator": f.aggregator, "arm": f.arm, "hp": f.hp, "budget_kind": kind, "budget_value": value,
                         "n_tiles_used": b.n if a0 else len(stored[(b.cohort, b.name, d)]), "regime": regime,
                         "outer_fold": NO_FOLD, "split": "external", "seed": f.seed, "draw": d, "patient_id": b.name,
                         "y_true": label_value(b.y, classes), **{f"score_{c}": float(prob[i]) for i, c in enumerate(classes)},
                         "threshold_val": threshold, "best_epoch": saved.get("best_epoch"), "git_commit": commit,
                         "config_hash": cfg.sha256})
    frame = pd.DataFrame(rows)
    if len(classes) == 2 and len(frame):
        frame["y_true"] = frame["y_true"].astype("Int8")
    return frame, {"threshold_val": threshold, "best_epoch": saved.get("best_epoch"), "bags": len(bags)}


def _write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, path)


def _init(state: dict) -> None:
    import torch

    _STATE.update(state)
    torch.set_num_threads(state["threads"])
    _STATE["cfg"] = load_config()
    _STATE["data"] = {}


def cohort_data(cfg, cohort: str):
    """The bags, packed caches and stored draws of one external cohort, shared by the runs of a process."""
    from aim1.train.train_mil import TaskData

    return TaskData(cfg, loader=lambda c, task, encoder: load_external(c, cohort, task, encoder))


def _data(cohort: str):
    if cohort not in _STATE["data"]:
        _STATE["data"][cohort] = cohort_data(_STATE["cfg"], cohort)
    return _STATE["data"][cohort]


def packed_inputs(cfg, spec: ScoreSpec) -> list[Path]:
    """The files that a run on the packed caches reads, for its provenance."""
    return [model_path(cfg, spec.final), label_file(cfg, spec.cohort), cfg.output("bags") / spec.cohort / "bags.tsv",
            cfg.output("packed") / spec.cohort / f"{spec.final.encoder}_index.tsv"]


def run_one(spec: ScoreSpec, cfg, data, device: str, commit: str, gpu_name: str, scorer=score_final,
            inputs=packed_inputs, step: str = "external_scores") -> tuple[str, str]:
    """Score one run and write its prediction file and record. Returns (status, message). `scorer(spec, cfg, data,
    device)` gives the rows and the summary of the run, and `inputs(cfg, spec)` the files for its provenance; the
    defaults score a final model on the packed caches (the EAGLE heads give their own, `aim1.train.eagle_final`)."""
    record = {"run_key": spec.key, "cohort": spec.cohort, **asdict(spec.final), "status": "running",
              "config_hash": cfg.sha256, "git_commit": commit, "start": now(), "end": None, "host": socket.gethostname(),
              "device": device, "gpu": gpu_name, "error": None}
    _write_json(record_path(cfg, spec), record)
    try:
        out = prediction_path(cfg, spec)
        if out.exists():
            raise FileExistsError(f"{out} exists: a cohort is scored once")
        frame, info = scorer(spec, cfg, data, device)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.stem}.{os.getpid()}.tmp{out.suffix}")
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, out)
        write_provenance(out, inputs=inputs(cfg, spec), config_path=cfg.path,
                         extra={"step": step, "run": spec.key, "cohort": spec.cohort, **info})
        record.update(status="complete", end=now(), rows=len(frame), **info)
        message = f"{len(frame)} rows on {info['bags']} bags, threshold {info['threshold_val']:.4f}"
    except Exception:
        record.update(status="failed", end=now(), error=traceback.format_exc())
        message = traceback.format_exc().strip().splitlines()[-1]
    _write_json(record_path(cfg, spec), record)
    return record["status"], message


def _one(spec: ScoreSpec) -> tuple[str, str, str]:
    s = _STATE
    status, message = run_one(spec, s["cfg"], _data(spec.cohort), s["device"], s["commit"], s["gpu_name"])
    return spec.key, status, message


def todo(cfg, specs: list[ScoreSpec], worker: int, workers: int) -> tuple[list[ScoreSpec], list[str]]:
    """The runs of this worker that are not complete, and the problems that stop the worker."""
    repeated = duplicate_keys(specs)
    mine, problems = [], [f"{k}: the run key occurs more than once in the run list" for k in repeated]
    for spec in specs:
        if worker_of(spec.key, workers) != worker or spec.key in repeated:
            continue
        rec = record_path(cfg, spec)
        if rec.is_file() and json.loads(rec.read_text())["status"] == "complete":
            continue
        if prediction_path(cfg, spec).exists():
            problems.append(f"{spec.key}: a prediction file exists but the record is not complete; check it")
        elif not model_path(cfg, spec.final).is_file():
            problems.append(f"{spec.key}: the final model {model_path(cfg, spec.final)} is missing")
        else:
            mine.append(spec)
    return mine, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    lists = sub.add_parser("lists", help="write the run list of some cohorts")
    lists.add_argument("--finals", required=True, help="<out>_final.tsv of `final_models lists`")
    lists.add_argument("--cohorts", nargs="+", required=True)
    lists.add_argument("--out", required=True, help="the new run list (TSV)")
    score = sub.add_parser("score", help="score the runs of one worker")
    score.add_argument("--runs", required=True)
    score.add_argument("--worker", type=int, default=0)
    score.add_argument("--workers", type=int, default=1)
    score.add_argument("--gpu", type=int, help="the GPU of this worker (default: the CPU)")
    score.add_argument("--fits-per-gpu", type=int, help="default: training.fits_per_gpu")
    score.add_argument("--threads", type=int, default=4, help="CPU threads of each run")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "lists":
        out = check_output(cfg, args.out)
        specs = score_specs(cfg, read_finals(args.finals), args.cohorts)
        write_scores(specs, out)
        write_provenance(out, inputs=[Path(args.finals)], config_path=cfg.path,
                         extra={"step": "external_scores", "cohorts": args.cohorts, "runs": len(specs)})
        print(f"{len(specs)} scoring runs: {out}")
        return 0

    if not 0 <= args.worker < args.workers:
        parser.error("give 0 <= --worker < --workers")
    if git_dirty():
        parser.error("the code has changes that are not committed; commit them first")
    specs = read_scores(args.runs)
    mine, problems = todo(cfg, specs, args.worker, args.workers)
    for p in problems:
        print(f"STOP {p}")
    if problems:
        return 1
    device, gpu_name = "cpu", "cpu"
    if args.gpu is not None:
        import torch
        device, gpu_name = f"cuda:{args.gpu}", torch.cuda.get_device_name(args.gpu)
    k = args.fits_per_gpu or int(cfg["training"]["fits_per_gpu"])
    mine.sort(key=lambda s: (s.cohort, s.final.encoder, s.final.task, s.final.arm, s.final.budget, s.final.seed))
    print(f"worker {args.worker} of {args.workers}: {len(mine)} runs on {gpu_name} ({device}), {k} at a time", flush=True)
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
