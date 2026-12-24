"""Provenance file: a small JSON file next to each output.

It records the git commit, the configuration hash, the input hashes, the date and
the command. For an output `x.tsv` the file is `x.tsv.provenance.json`; for an
output directory `trident/` it is `trident.provenance.json`, beside the directory.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from aim1.config import REPO_ROOT
from aim1.versions import git_commit, sha256_artifact


def provenance_path(output: str | Path) -> Path:
    output = Path(output)
    return output.with_name(output.name + ".provenance.json")


# Changed or new files here mean that the output does not come from the recorded commit.
CODE_PATHS = ("src", "configs", "figures", "inputs", "pyproject.toml", "uv.lock")


def git_dirty(repo: Path = REPO_ROOT, paths: tuple[str, ...] = CODE_PATHS) -> bool:
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all", "--", *paths],
        capture_output=True, text=True, check=True,
    ).stdout
    return bool(status.strip())


def write_provenance(
    output: str | Path,
    inputs: Iterable[str | Path] = (),
    config_path: str | Path | None = None,
    command: list[str] | None = None,
    extra: dict | None = None,
    append: bool = False,
) -> Path:
    """Write the provenance file. With `append`, keep the earlier records of a
    re-run output (for example a Trident job directory) and add this one."""
    record = {
        "output": str(output),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config_sha256": sha256_artifact(config_path) if config_path else None,
        "inputs": {str(p): sha256_artifact(p) for p in inputs},
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command if command is not None else sys.argv,
    }
    if extra:
        record["extra"] = extra
    path = provenance_path(output)
    content = record
    if append and path.is_file():
        earlier = json.loads(path.read_text())
        content = (earlier if isinstance(earlier, list) else [earlier]) + [record]
    elif append:
        content = [record]
    path.write_text(json.dumps(content, indent=2) + "\n")
    return path
