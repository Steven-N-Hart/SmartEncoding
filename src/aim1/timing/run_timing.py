"""The measurement tools of the timing campaign.
The measured pipelines are in aim1.timing.pipelines, trident_pipeline and eagle_pipeline.

Run from the root of the repository, after `source configs/env.sh`. Nothing here starts a GPU job:

    uv run python -m aim1.timing.run_timing hardware --out $W/timing/raw/hardware_v1.json
    uv run python -m aim1.timing.run_timing cold-check --cohort tcga_brca --slide <slide id>
    uv run python -m aim1.timing.run_timing table --cache warm --out $W/timing/raw/sweep_runs_v1.tsv

- `hardware` records the GPUs, the timing GPU (`timing.gpu`, with its PCI bus id), the CPU, the RAM, the storage
  of `$D`, the driver, CUDA, PyTorch and Python versions. Compare it with the hardware sentence in the Methods, "Compute
  measurement".
- `cold-check` reads one slide of the timing set, shows its pages in the page cache with `fincore`, removes them
  with `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` (no root access) and shows them again.
  `make_cold` stops a run that would start cold on a file that still has pages in the cache.
- `EnergyMeter` reads the total energy counter of the timing GPU from the NVIDIA Management Library, through
  `libnvidia-ml.so.1`, so no package is needed. The pipeline runner resolves the configured PCI bus
  to a GPU UUID for CUDA and passes the same PCI bus to the energy counter.
- `StageTimer` times the six stages (`STAGES`), with a CUDA synchronize at the end of each, and the total time
  from its creation: the time from opening the slide file to the slide-level output.
- `write_run` keeps each run in `$W/timing/raw/<pipeline>/<slide>__<cache state>__<budget>__r<repeat>.json`. A run is
  never overwritten and no repeat is deleted. `table` collects the runs in one table with the
  columns of `aim1.analysis.timing_fit` (`pipeline`, `slide_id`, `budget`, `repeat`, `seconds`) first, then the stage
  times (`<stage>_s`), the energy and the cache state. A count budget has no fraction, so its `budget` is empty.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from aim1.analysis.timing_fit import COLUMNS
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

STAGES = ("open_mask", "low_mag", "select", "read_tiles", "encode", "aggregate")
CACHE_STATES = ("warm", "cold")
EXTRA_COLUMNS = ["cohort", "encoder", "budget_label", "cache_state"]
# The measured denominators and execution settings that the timing displays use.
DISPLAY_COLUMNS = ["selected_tiles", "n_tiles", "arm", "aggregator", "task", "precision",
                   "batch_size", "num_workers", "pci_bus_id", "gpu_uuid", "status", "mode"]


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def parse_meminfo(text: str) -> int:
    """MemTotal of /proc/meminfo in bytes."""
    return int(re.search(r"^MemTotal:\s+(\d+) kB", text, re.M).group(1)) * 1024


def parse_cpuinfo(text: str) -> dict:
    """The model name and the number of threads of /proc/cpuinfo."""
    models = re.findall(r"^model name\s*:\s*(.+)$", text, re.M)
    return {"model": models[0].strip(), "threads": len(models)}


def parse_gpus(text: str) -> list[dict]:
    """The rows of `nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        index, name, bus, driver, memory = (x.strip() for x in line.split(","))
        gpus.append({"index": int(index), "name": name, "pci_bus_id": bus, "driver": driver, "memory_mib": int(memory)})
    return gpus


def parse_disks(text: str) -> list[dict]:
    """The physical disks of `lsblk -s -P -n -o NAME,TYPE,ROTA,TRAN,MODEL`: name, transport, rotational flag, model."""
    disks = []
    for line in text.strip().splitlines():
        f = dict(re.findall(r'(\w+)="([^"]*)"', line))
        if f["TYPE"] == "disk":
            disks.append({"name": f["NAME"], "transport": f["TRAN"], "rotational": f["ROTA"] == "1", "model": f["MODEL"]})
    return disks


def hardware_record(path, gpu: int, run=_run, meminfo: str | None = None, cpuinfo: str | None = None) -> dict:
    """The machine of the timing campaign. `path` is a place on the storage of the slides."""
    import torch

    gpus = parse_gpus(run(["nvidia-smi", "--query-gpu=index,name,pci.bus_id,driver_version,memory.total",
                           "--format=csv,noheader,nounits"]))
    timing = [g for g in gpus if g["index"] == gpu]
    if not timing:
        raise ValueError(f"GPU {gpu} is not on this machine ({len(gpus)} GPUs)")
    source, fstype, mount = run(["findmnt", "-n", "-o", "SOURCE,FSTYPE,TARGET", "-T", str(path)]).split()[:3]
    disks = parse_disks(run(["lsblk", "-s", "-P", "-n", "-o", "NAME,TYPE,ROTA,TRAN,MODEL", source]))
    return {"host": socket.gethostname(), "kernel": platform.release(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpus": gpus, "timing_gpu": timing[0],
            "cpu": parse_cpuinfo(cpuinfo if cpuinfo is not None else Path("/proc/cpuinfo").read_text()),
            "ram_bytes": parse_meminfo(meminfo if meminfo is not None else Path("/proc/meminfo").read_text()),
            "storage": {"source": source, "fstype": fstype, "mount": mount, "disks": disks}}


def slide_files(path) -> list[Path]:
    """The files of a slide that its pages are removed from the page cache for: the file, and for an MRXS slide the
    files of its data folder."""
    path = Path(path)
    folder = path.with_suffix("")
    if path.suffix.lower() == ".mrxs" and folder.is_dir():
        return [path, *sorted(p for p in folder.rglob("*") if p.is_file())]
    return [path]


def cached_bytes(path) -> int:
    """The bytes of a file that are in the page cache (`fincore`)."""
    return int(_run(["fincore", "--bytes", "--noheadings", "-o", "RES", str(path)]).split()[0])


def drop_page_cache(paths) -> None:
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def make_cold(paths) -> None:
    """Remove the pages of the files from the page cache and stop if one still has pages."""
    paths = list(paths)
    drop_page_cache(paths)
    for path in paths:
        n = cached_bytes(path)
        if n:
            raise RuntimeError(f"{path} still has {n} bytes in the page cache after posix_fadvise")


def _cuda_sync() -> None:
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


class StageTimer:
    """The time of each stage (`STAGES`) and the total time from the creation of the timer."""

    def __init__(self, clock=time.perf_counter, sync=_cuda_sync):
        self._clock, self._sync = clock, sync
        self._start = clock()
        self.stages: dict[str, float] = {}

    def stage(self, name: str):
        if name not in STAGES:
            raise ValueError(f"{name} is not a stage; the stages are {', '.join(STAGES)}")
        return _Stage(self, name)

    def total(self) -> float:
        self._sync()
        return self._clock() - self._start


class _Stage:
    def __init__(self, timer: StageTimer, name: str):
        self.timer, self.name = timer, name

    def __enter__(self):
        self._t0 = self.timer._clock()

    def __exit__(self, *exc):
        self.timer._sync()
        t = self.timer.stages
        t[self.name] = t.get(self.name, 0.0) + self.timer._clock() - self._t0


class Nvml:
    """The total energy counter of a GPU, from `libnvidia-ml.so.1` (raises OSError if the library is missing)."""

    def __init__(self, library: str = "libnvidia-ml.so.1"):
        self._lib = ctypes.CDLL(library)
        self._check(self._lib.nvmlInit_v2(), "nvmlInit_v2")

    @staticmethod
    def _check(code: int, name: str) -> None:
        if code != 0:
            raise RuntimeError(f"{name} returned the NVML error {code}")

    def energy_mj(self, index: int | str) -> int:
        """Millijoules since driver load. A string identifies a PCI bus; an integer is a legacy NVML index."""
        handle, mj = ctypes.c_void_p(), ctypes.c_ulonglong()
        if isinstance(index, str):
            self._check(self._lib.nvmlDeviceGetHandleByPciBusId_v2(index.encode(), ctypes.byref(handle)),
                        "nvmlDeviceGetHandleByPciBusId_v2")
        else:
            self._check(self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(handle)),
                        "nvmlDeviceGetHandleByIndex_v2")
        self._check(self._lib.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(mj)),
                    "nvmlDeviceGetTotalEnergyConsumption")
        return int(mj.value)


class EnergyMeter:
    """`with EnergyMeter(gpu) as meter: ...` then `meter.joules`: the energy of the GPU during the block."""

    def __init__(self, index: int | str, nvml=None):
        self.index, self._nvml, self.joules = index, nvml, float("nan")

    def __enter__(self):
        self._nvml = self._nvml or Nvml()
        self._start = self._nvml.energy_mj(self.index)
        return self

    def __exit__(self, *exc):
        self.joules = (self._nvml.energy_mj(self.index) - self._start) / 1000.0


def run_path(raw_dir, record: dict) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", record["pipeline"]):
        raise ValueError(f"the pipeline name {record['pipeline']!r} must have letters, digits, _, . and - only")
    name = f"{record['slide_id']}__{record['cache_state']}__{record['budget_label']}__r{record['repeat']}.json"
    return Path(raw_dir) / record["pipeline"] / name


def write_run(raw_dir, record: dict) -> Path:
    """Keep one run. `record` has the keys of `COLUMNS`, `EXTRA_COLUMNS`, `stages` (seconds of each stage), and may have
    `energy_j`, `git_commit` and `host`. A run is never overwritten."""
    bad = sorted(set(record["stages"]) - set(STAGES))
    if bad:
        raise ValueError(f"{bad} are not stages; the stages are {', '.join(STAGES)}")
    if record["cache_state"] not in CACHE_STATES:
        raise ValueError(f"the cache state is {record['cache_state']}, not one of {CACHE_STATES}")
    if sum(record["stages"].values()) > record["seconds"] * (1 + 1e-9):
        raise ValueError(f"the stages take more than the run ({sum(record['stages'].values())} of {record['seconds']} s)")
    path = run_path(raw_dir, record)
    if path.exists():
        raise FileExistsError(f"{path} exists: keep every run")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def runs_table(raw_dir, cache_state: str | None = None) -> pd.DataFrame:
    """The runs under `raw_dir`: the columns of the fit, then the extra columns, the stage times and the energy."""
    failures = sorted(Path(raw_dir).glob("*__failure.json"))
    if failures:
        raise ValueError(f"Failed timing attempts are retained in {raw_dir}: {failures[0].name}")
    rows = []
    for path in sorted(Path(raw_dir).glob("*/*.json")):
        if path.name.endswith(".provenance.json"):
            continue
        r = json.loads(path.read_text())
        if r.get("status", "ok") != "ok":
            raise ValueError(f"Unusable timing run retained at {path}: {r.get('error')}")
        if cache_state and r["cache_state"] != cache_state:
            continue
        rows.append({**{c: r.get(c) for c in COLUMNS + EXTRA_COLUMNS},
                     **{f"{s}_s": r["stages"].get(s) for s in STAGES},
                     "energy_j": r.get("energy_j"), "git_commit": r.get("git_commit"), "host": r.get("host"),
                     **{c: r.get(c) for c in DISPLAY_COLUMNS}})
    table = pd.DataFrame(rows, columns=COLUMNS + EXTRA_COLUMNS + [f"{s}_s" for s in STAGES]
                         + ["energy_j", "git_commit", "host"] + DISPLAY_COLUMNS)
    for c in ["budget", "seconds", "energy_j"] + [f"{s}_s" for s in STAGES]:
        table[c] = pd.to_numeric(table[c], errors="coerce")
    return table.sort_values(["pipeline", "slide_id", "cache_state", "budget_label", "repeat"], ignore_index=True)


def join_runs(cfg, raws, cache_state=None, sweep_only=False, fit_names=False) -> pd.DataFrame:
    """The runs of several directories in one table. A run in two directories, or a table with a duplicate
    run, stops the join. `sweep_only` keeps the slides of the sweep subset and the runs with a fraction budget."""
    table = pd.concat([runs_table(r, cache_state) for r in raws], ignore_index=True)
    if sweep_only:
        members = pd.read_csv(cfg.output("timing") / "timing_set.tsv", sep="\t", dtype={"slide_id": str})
        keep = members[members["sweep_subset"].astype(str).str.lower().eq("true")]
        pairs = set(zip(keep["cohort"], keep["slide_id"]))
        in_subset = pd.Series([p in pairs for p in zip(table["cohort"], table["slide_id"])], index=table.index)
        table = table[in_subset & table["budget"].notna()]
    if fit_names:
        table["pipeline"] = table["arm"].replace({"A0": "A1"}) + ":" + table["encoder"]
    key = ["pipeline", "cohort", "slide_id", "cache_state", "budget_label", "repeat"]
    if table.duplicated(key).any():
        raise ValueError(f"Duplicate runs in the joined table, for example {table[table.duplicated(key)].iloc[0][key].tolist()}")
    return table.sort_values(["pipeline", "slide_id", "cache_state", "budget_label", "repeat"], ignore_index=True)


def timing_slide(cfg, cohort: str, slide: str) -> Path:
    """The file of a slide of the timing set."""
    members = pd.read_csv(cfg.output("timing") / "timing_set.tsv", sep="\t", dtype=str)
    if not ((members["cohort"] == cohort) & (members["slide_id"] == slide)).any():
        raise ValueError(f"{cohort} {slide} is not in the timing set")
    manifest = pd.read_csv(cfg.output("manifests") / f"{cohort}.tsv", sep="\t", dtype=str)
    return Path(manifest.loc[manifest["slide_id"] == slide, "path"].item())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser("hardware", help="record the machine")
    h.add_argument("--out", required=True, help="the new record (JSON)")
    c = sub.add_parser("cold-check", help="show the page cache of one slide before and after the removal")
    c.add_argument("--cohort", required=True)
    c.add_argument("--slide", required=True)
    t = sub.add_parser("table", help="collect the kept runs in one table")
    t.add_argument("--out", required=True, help="the new table (TSV)")
    t.add_argument("--cache", choices=CACHE_STATES, help="only the runs with this cache state")
    t.add_argument("--raw", action="append", help="a directory of runs (repeat the option to join several); default: $W/timing/raw")
    t.add_argument("--sweep-only", action="store_true",
                   help="only the slides of the sweep subset and the runs with a fraction budget")
    t.add_argument("--fit-names", action="store_true",
                   help="name each pipeline <arm>:<encoder>, with A0 as A1, so one fit has all its budgets")
    args = parser.parse_args(argv)
    cfg = load_config()
    raws = [Path(r) for r in (getattr(args, "raw", None) or [cfg.output("timing").parent / "raw"])]

    if args.command == "hardware":
        out = check_output(cfg, args.out)
        record = hardware_record(cfg.data_root, int(cfg["timing"]["gpu"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n")
        write_provenance(out, config_path=cfg.path, extra={"step": "hardware_record"})
        print(json.dumps(record, indent=2))
        return 0

    if args.command == "cold-check":
        files = slide_files(timing_slide(cfg, args.cohort, args.slide))
        for f in files:
            with open(f, "rb") as fh:   # a read that fills the page cache, so the check does not start empty
                while fh.read(1 << 24):
                    pass
        before = sum(cached_bytes(f) for f in files)
        make_cold(files)
        after = sum(cached_bytes(f) for f in files)
        size = sum(f.stat().st_size for f in files)
        print(f"{args.cohort} {args.slide}: {size} bytes; in the page cache {before} before and {after} after "
              f"posix_fadvise")
        return 0

    out = check_output(cfg, args.out)
    table = join_runs(cfg, raws, args.cache, args.sweep_only, args.fit_names)
    table.to_csv(out, sep="\t", index=False, float_format="%.12g")  # full precision: the display script checks that the stage times do not exceed the total
    write_provenance(out, config_path=cfg.path, extra={"step": "timing_table", "runs": len(table), "cache": args.cache})
    print(f"{len(table)} runs: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
