"""Run keys, run records and the run registry.

A run is one fit (or, in the secondary regime, one application of an A0 model) with
these fields: task, encoder, aggregator, arm, budget, regime, outer fold, seed index and
hyperparameter configuration (`h<i>`, the i-th entry of `training.hparam_grid`). A0 has the
budget `all` and the regime `none`; a sparse arm has a budget name of `seeds.budget()`
and the regime `primary` or `secondary`. The run key joins the fields with `__`.

Each run writes its own record, `paths.outputs.runs`/records/<run key>.json, so that no
two processes or hosts write to one file. A record has the run fields, the status
(`running`, `complete` or `failed`), the configuration hash, the git commit, the start and
end times, the host, the GPU and the splits that it predicted. The registry table is made
from the records:

    uv run python -m aim1.train.registry --out $W/runs/v1/registry_<date>.tsv

A worker of n (`--worker i --workers n`) takes the runs whose key has a SHA-256 hash
equal to i modulo n (`worker_of`), so the workers need no shared queue and no lock files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

REGIMES = ("none", "primary", "secondary")


@dataclass(frozen=True)
class RunSpec:
    task: str
    encoder: str
    aggregator: str
    arm: str
    budget: str
    regime: str
    outer_fold: int
    seed: int
    hp: str

    def __post_init__(self):
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime {self.regime!r}")
        if (self.arm == "A0") != (self.budget == "all") or (self.arm == "A0") != (self.regime == "none"):
            raise ValueError(f"{self.key}: A0 has budget 'all' and regime 'none', and only A0 has them")
        if not self.hp.startswith("h") or not self.hp[1:].isdigit():
            raise ValueError(f"{self.key}: the hyperparameter field is h<i>, not {self.hp!r}")
        for f in fields(self):
            if "__" in str(getattr(self, f.name)):
                raise ValueError(f"the field {f.name} must not contain '__'")

    @property
    def key(self) -> str:
        return "__".join([self.task, self.encoder, self.aggregator, self.arm, self.budget, self.regime,
                          f"fold{self.outer_fold}", f"seed{self.seed}", self.hp])

    @property
    def hp_index(self) -> int:
        return int(self.hp[1:])

    def a0(self) -> "RunSpec":
        """The A0 run of the same task, encoder, aggregator, fold, seed and configuration."""
        return RunSpec(self.task, self.encoder, self.aggregator, "A0", "all", "none", self.outer_fold, self.seed, self.hp)

    @classmethod
    def from_row(cls, row) -> "RunSpec":
        row = dict(row)
        return cls(**{f.name: (int(row[f.name]) if f.type in (int, "int") else str(row[f.name])) for f in fields(cls)})


RUN_COLUMNS = [f.name for f in fields(RunSpec)]


def worker_of(key: str, workers: int) -> int:
    """The worker of a run: a stable hash of the run key (not Python's `hash`) modulo n."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % int(workers)


def read_runs(path) -> list[RunSpec]:
    table = pd.read_csv(path, sep="\t", dtype=str)
    missing = set(RUN_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"{path}: the run list has no column {', '.join(sorted(missing))}")
    runs = [RunSpec.from_row(r) for r in table[RUN_COLUMNS].to_dict("records")]
    keys = [r.key for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: a run is in the list more than once")
    return runs


def write_runs(runs: list[RunSpec], path) -> None:
    pd.DataFrame([asdict(r) for r in runs], columns=RUN_COLUMNS).to_csv(path, sep="\t", index=False)


def record_path(runs_dir, key: str) -> Path:
    return Path(runs_dir) / "records" / f"{key}.json"


def read_record(runs_dir, key: str) -> dict | None:
    p = record_path(runs_dir, key)
    return json.loads(p.read_text()) if p.is_file() else None


def write_record(runs_dir, record: dict) -> Path:
    """Write a record in one step (a temporary file, then a rename)."""
    p = record_path(runs_dir, record["run_key"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, p)
    return p


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_record(spec: RunSpec, cfg_hash: str, commit: str, device: str, gpu_name: str, splits) -> dict:
    return {"run_key": spec.key, **asdict(spec), "status": "running", "config_hash": cfg_hash,
            "git_commit": commit, "start": now(), "end": None, "host": socket.gethostname(),
            "device": device, "gpu": gpu_name, "splits": list(splits), "error": None}


def build_registry(runs_dir) -> pd.DataFrame:
    """The registry table: one row for each record."""
    records = [json.loads(p.read_text()) for p in sorted((Path(runs_dir) / "records").glob("*.json"))]
    table = pd.DataFrame(records)
    if len(table):
        table["splits"] = table["splits"].map(lambda s: ",".join(s))
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the new registry table (TSV)")
    parser.add_argument("--runs-dir", help="default: paths.outputs.runs")
    args = parser.parse_args(argv)
    cfg = load_config()
    runs_dir = Path(args.runs_dir) if args.runs_dir else cfg.output("runs")
    out = check_output(cfg, args.out)
    table = build_registry(runs_dir)
    table.to_csv(out, sep="\t", index=False)
    counts = table["status"].value_counts().to_dict() if len(table) else {}
    write_provenance(out, config_path=cfg.path, extra={"step": "registry", "runs_dir": str(runs_dir), "status": counts})
    print(f"{len(table)} runs: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
