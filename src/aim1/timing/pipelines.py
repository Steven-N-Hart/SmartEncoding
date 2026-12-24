"""The eight timed pipelines of Supplementary Table 9.

Model loading, page-cache preparation and output serialization are outside the timer.
Every measured run opens the raw slide anew. No mask, coordinates, features or selector
scores are read from the production caches. Detector weights and thresholds are inputs.

`sweep` runs one `timing.sweep` entry, one warm run at each of its fractions, on the sweep subset.
`smoke` measures one slide; `estimate` measures only the first ten timing slides with exhaustive
Prov-GigaPath, then stops. `campaign` runs one pipeline on every timing slide, slide by slide, with the cache
states alternating (`--cache both`: warm, then cold). `timing.repeats` gives the number of repeats: run
the campaign once for each `--repeat` index, the later ones with `--resume` on the same --out directory.
`--subset sweep` runs the sweep subset only. A stopped campaign continues with `--resume`: it skips
the runs that are kept and never overwrites one. Use a new --out directory under $D.
EAGLE runs in $D/envs/stamp; other rows use the `aim1` environment.
Every mode requires an explicit aggregator and task (for the head's class count).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import tempfile
import time

import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.versions import git_commit
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output
from aim1.seeds import budget, seed
from aim1.select.arms import Bag, SELECT
from aim1.select.budgets import budget_tiles
from aim1.timing.run_timing import (EnergyMeter, STAGES, StageTimer, _cuda_sync, _run,
                                    cached_bytes, make_cold, run_path, slide_files, write_run)


def budget_of(spec, n):
    if n < 1:
        raise ValueError("Fresh segmentation/patching produced no tissue tiles")
    if "fraction" in spec:
        f = float(spec["fraction"])
        if not 0 < f <= 1:
            raise ValueError("Fraction must be in (0, 1]")
        return min(n, max(1, int(budget_tiles(n, [f])[0]))), budget(fraction=f)
    count = int(spec["count"])
    if count < 1:
        raise ValueError("Count must be positive")
    return min(n, count), budget(count=count)


def measure(backend, spec, row, repeat=0, timer=None):
    """Execute one slide with an injectable backend, so CPU tests can check the work charged to each stage."""
    timer = timer or StageTimer()
    with timer.stage("open_mask"):
        n = backend.open_mask(row)
    b, label = budget_of(spec, n)
    low = None
    if spec["arm"] in ("A4", "A5", "EAGLE"):
        with timer.stage("low_mag"):
            low = backend.low_mag()
    indices = np.arange(n)
    if spec["arm"] != "A0":
        with timer.stage("select"):
            # CARE's full CONCH pass is in side_data, hence entirely in Select.
            if spec["arm"] == "EAGLE":
                indices = backend.eagle_select(low, b)
            else:
                side = backend.side_data(low)
                draw = seed("test_bag", cohort=row["cohort"], bag=row["slide_id"],
                            grid=backend.grid, arm=spec["arm"], budget=label, draw=repeat)
                indices = SELECT[spec["arm"]](Bag(row["slide_id"], (row["slide_id"],), (n,)), b, draw, side)
    # `encode_tiles` measures read and encode separately inside its batched loop. Charge its
    # iterator setup/teardown to read_tiles, so no time is counted twice.
    start = time.perf_counter()
    features, encode_s = backend.read_encode(indices)
    _cuda_sync()
    elapsed = time.perf_counter() - start
    if encode_s < 0 or encode_s > elapsed:
        raise ValueError("Encoder time lies outside the read/encode interval")
    timer.stages["read_tiles"] = elapsed - encode_s
    timer.stages["encode"] = encode_s
    with timer.stage("aggregate"):
        output = backend.aggregate(features)
    seconds = timer.total()
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite pipeline output")
    return {"seconds": seconds, "stages": {s: timer.stages.get(s, 0.) for s in STAGES},
            "n_tiles": n, "selected_tiles": len(indices), "budget_label": label,
            "budget": spec.get("fraction"), "output_shape": list(np.shape(output))}


def idle_gpu(settings, run=_run, own_pid=None):
    """Bind the configured physical GPU by PCI bus, not its process-local CUDA number."""
    lines = run(["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid,utilization.gpu",
                 "--format=csv,noheader,nounits"])
    rows = [[p.strip() for p in line.split(",")] for line in lines.strip().splitlines()]
    selected = [r for r in rows if r[1].lower() == settings["pci_bus_id"].lower()]
    if len(selected) != 1 or int(selected[0][0]) != settings["gpu"]:
        raise RuntimeError("Timing GPU index and PCI bus do not match the recorded hardware")
    _, bus, uuid, utilization = selected[0]
    processes = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"])
    for line in processes.strip().splitlines():
        fields = [p.strip() for p in line.split(",")]
        if len(fields) == 2 and fields[0] == uuid and int(fields[1]) != own_pid:
            raise RuntimeError(f"Timing GPU is in use by PID {fields[1]}; no timing run started")
    if own_pid is None and int(utilization) != 0:
        raise RuntimeError("Timing GPU is not idle")
    return bus, uuid


def prepare_cache(path, state):
    paths = slide_files(path)
    if state == "cold":
        make_cold(paths)
    elif state == "warm":
        for p in paths:
            with p.open("rb") as stream:
                while stream.read(1024 * 1024):
                    pass
    else:
        raise ValueError(f"Unknown cache state {state}")
    counts = {str(p): cached_bytes(p) for p in paths}
    if state == "cold" and any(counts.values()):
        raise RuntimeError("Slide pages became cached before the cold run")
    if state == "warm" and any(counts[str(p)] < p.stat().st_size for p in paths):
        raise RuntimeError("Not all slide pages remained resident before the warm run")
    return counts


def timing_rows(cfg):
    members = pd.read_csv(cfg.output("timing") / "timing_set.tsv", sep="\t", dtype={"slide_id": str})
    rows = []
    for r in members.to_dict("records"):
        path = cfg.output("manifests") / f"{r['cohort']}.tsv"
        manifest = pd.read_csv(path, sep="\t", dtype={"slide_id": str})
        match = manifest[manifest.slide_id == r["slide_id"]]
        if len(match) != 1:
            raise ValueError(f"Timing slide missing or duplicated in {path}: {r['slide_id']}")
        rows.append({**match.iloc[0].to_dict(), **r})
    return rows


def campaign_plan(rows, caches, done):
    """The (slide, cache state) pairs still to run, slide by slide with the cache states alternating, without
    the pairs for which `done(row, cache)` is true (the runs that are kept already)."""
    return [(r, c) for r in rows for c in caches if not done(r, c)]


def sweep_specs(entry):
    """One spec for each fraction of a `timing.sweep` entry."""
    base = {k: v for k, v in entry.items() if k != "fractions"}
    return [{**base, "fraction": f} for f in entry["fractions"]]


def estimate(records, population):
    """A transparent first-ten extrapolation, not a claim that it represents the stratified set."""
    times = np.array([r["seconds"] for r in records])
    return {"measured_slides": len(times), "timing_slides": population,
            "mean_seconds": float(times.mean()), "median_seconds": float(np.median(times)),
            "min_seconds": float(times.min()), "max_seconds": float(times.max()),
            "hours_one_cache_state": float(times.mean() * population / 3600),
            "hours_two_cache_states_if_equal": float(times.mean() * population * 2 / 3600),
            "limitation": "First ten in stored order, not a representative sample. Warm and cold costs may differ.",
            "next_action": "Review the estimate before any further campaign runs."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "estimate", "campaign", "sweep"])
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--aggregator", choices=["abmil", "mean"], required=True)
    parser.add_argument("--task", required=True, help="Cell's task; sets the number of output classes")
    parser.add_argument("--cache", choices=["warm", "cold", "both"], required=True,
                        help="both: campaign only; each slide warm, then cold")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort")
    parser.add_argument("--slide")
    parser.add_argument("--repeat", type=int, default=0, help="Repeat index, starting at zero")
    parser.add_argument("--subset", choices=["all", "sweep"], default="all",
                        help="campaign only: every timing slide, or the sweep subset")
    parser.add_argument("--resume", action="store_true", help="campaign only: continue in an existing --out directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    settings = cfg["timing"]
    table = settings["sweep"] if args.mode == "sweep" else settings["pipelines"]
    if args.pipeline not in table:
        parser.error(f"{args.pipeline} is not in timing.{'sweep' if args.mode == 'sweep' else 'pipelines'}")
    spec = table[args.pipeline]
    specs = sweep_specs(spec) if args.mode == "sweep" else [spec]
    repeats = settings["repeats"]["A0" if spec["arm"] == "A0" else "sparse"]
    if not 0 <= args.repeat < repeats:
        parser.error(f"Repeat must be between 0 and {repeats - 1}")
    if args.mode == "estimate" and (args.pipeline != "a0_gigapath" or args.slide or args.cohort):
        parser.error("estimate runs only the first ten stored slides of a0_gigapath")
    if args.mode in ("campaign", "sweep") and (args.slide or args.cohort):
        parser.error("campaign and sweep run every slide of their set")
    if args.mode == "sweep" and (args.cache != "warm" or args.subset != "sweep" or args.repeat != 0):
        parser.error("sweep runs the sweep subset, warm, repeat 0")
    if (args.cache == "both" or args.resume or args.subset != "all") and args.mode not in ("campaign", "sweep"):
        parser.error("--cache both, --resume and --subset are for campaign and sweep")
    if args.cache == "both" and args.mode == "sweep":
        parser.error("sweep runs a warm cache only")
    if bool(args.slide) != bool(args.cohort):
        parser.error("Give both --cohort and --slide, or neither")
    if args.task not in cfg["training"]["tasks"]:
        parser.error("Task must be in training.tasks")
    if spec["arm"] == "EAGLE" and args.aggregator != "mean":
        parser.error("EAGLE uses the mean of its selected CLS embeddings")
    if args.resume:
        out = Path(args.out)
        if not out.resolve().is_relative_to(cfg.data_root.resolve()) or not out.is_dir():
            parser.error("--resume needs the existing campaign directory below $D")
    else:
        out = check_output(cfg, args.out)
    rows = timing_rows(cfg)
    population = len(rows)
    if args.subset == "sweep":
        rows = [r for r in rows if r["sweep_subset"]]
    if args.slide:
        rows = [r for r in rows if r["cohort"] == args.cohort and r["slide_id"] == args.slide]
    limit = {"smoke": 1, "estimate": settings["estimate_slides"], "campaign": len(rows), "sweep": len(rows)}[args.mode]
    rows = rows[:limit]
    if len(rows) != limit:
        raise ValueError("Requested slides are not in the timing set")
    bus, uuid = idle_gpu(settings)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid)
    import torch
    torch.set_num_threads(settings["cpu_threads"])
    # A shared advisory lock prevents two instances of this runner. nvidia-smi
    # also checks jobs started by other tools before and after every measurement.
    lock_path = cfg.data_root / "tmp/timing_gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(parents=True, exist_ok=args.resume)
        write_provenance(out, inputs=[cfg.output("timing") / "timing_set.tsv"], config_path=cfg.path, append=args.resume,
                         extra={"status": "resumed" if args.resume else "started",
                                "arguments": vars(args) | {"out": str(out)}})
        records = []
        caches = ["warm", "cold"] if args.cache == "both" else [args.cache]
        todo = []
        for sp in specs:
            label = budget_of(sp, 1)[1]
            kept = lambda r, c, label=label: run_path(out, {"pipeline": args.pipeline, "slide_id": r["slide_id"], "cache_state": c,
                                                           "budget_label": label, "repeat": args.repeat}).exists()
            todo += [(r, c, sp) for r, c in campaign_plan(rows, caches, kept if args.resume else (lambda r, c: False))]
        print(f"{len(todo)} runs to do, {len(rows) * len(caches) * len(specs) - len(todo)} kept", flush=True)
        for row, cache, spec in todo:
            idle_gpu(settings, own_pid=os.getpid())
            with tempfile.TemporaryDirectory(prefix="timing_", dir=cfg.data_root / "tmp") as scratch:
                if spec["arm"] == "EAGLE":
                    from aim1.timing.eagle_pipeline import EaglePipeline
                    backend = EaglePipeline(cfg, spec, row, Path(scratch), args.aggregator, args.task)
                else:
                    from aim1.timing.trident_pipeline import TridentPipeline
                    backend = TridentPipeline(cfg, spec, row, Path(scratch), args.aggregator, args.task)
                try:
                    _cuda_sync()
                    idle_gpu(settings, own_pid=os.getpid())
                    cache_bytes = prepare_cache(row["path"], cache)
                    with EnergyMeter(bus) as meter:
                        result = measure(backend, spec, row, repeat=args.repeat)
                    contamination = None
                    try:
                        idle_gpu(settings, own_pid=os.getpid())
                    except RuntimeError as exc:
                        contamination = str(exc)
                    record = {**result, "pipeline": args.pipeline, "encoder": spec["encoder"],
                              "arm": spec["arm"], "mode": args.mode,
                              "cohort": row["cohort"], "slide_id": row["slide_id"], "repeat": args.repeat,
                              "cache_state": cache, "cache_bytes_before": cache_bytes,
                              "energy_j": meter.joules, "pci_bus_id": bus, "gpu_uuid": uuid,
                              "aggregator": args.aggregator, "task": args.task,
                              "precision": settings["precision"][spec["encoder"]],
                              "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
                              "git_commit": git_commit(), "host": socket.gethostname(),
                              "status": "contaminated" if contamination else "ok", "error": contamination}
                    dest = write_run(out, record)
                    write_provenance(dest, inputs=backend.inputs, config_path=cfg.path,
                                     extra={"source_slide": row["path"], "cache_bytes_before": cache_bytes})
                    records.append(record)
                    print(f"{row['slide_id']} {cache}: {result['selected_tiles']}/{result['n_tiles']} tiles, "
                          f"{result['seconds']:.2f} s, {meter.joules:.1f} J", flush=True)
                    if contamination:
                        raise RuntimeError(f"Run retained but not usable: {contamination}")
                except Exception as exc:
                    failure = out / f"{row['cohort']}__{row['slide_id']}__failure.json"
                    failure.write_text(json.dumps({"error": str(exc), "type": type(exc).__name__}) + "\n")
                    write_provenance(failure, config_path=cfg.path)
                    raise
                finally:
                    backend.close()
                    del backend
                    torch.cuda.empty_cache()
        if args.mode == "estimate":
            dest = out / "estimate.json"
            dest.write_text(json.dumps(estimate(records, population), indent=2) + "\n")
            write_provenance(dest, config_path=cfg.path)
            print(dest.read_text(), flush=True)
        write_provenance(out, config_path=cfg.path, append=True,
                         extra={"status": "complete", "runs": len(records), "stopped_before_campaign": args.mode not in ("campaign", "sweep")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
