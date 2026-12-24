"""Hashes of files and the commits of the code: what a provenance file records.

`sha256_artifact` hashes a file, a directory (every relative path and file hash, sorted) or one
top-level section of a YAML file (`<file>#<section>`, hashed after parsing, so other sections and
the layout of the file can change). `git_commit` is the commit of this repository, and
`check_clone` stops when a clone of another group's code (Trident, PreservedSiteCV, EAGLE, CARE)
is not at its pinned commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import yaml

from aim1.config import REPO_ROOT

_CHUNK = 8 << 20


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_dir(path: str | Path) -> str:
    """Hash of a directory: every file's relative path and hash, in sorted order."""
    root = Path(path)
    lines = []
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for name in filenames:
            f = Path(dirpath) / name
            lines.append(f"{f.relative_to(root).as_posix()}\0{sha256_file(f)}\n")
    return hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()


def _split(path: str | Path) -> tuple[Path, str | None]:
    text = str(path)
    file, _, section = text.partition("#")
    return Path(file), (section or None)


def sha256_section(path: str | Path, section: str) -> str:
    data = yaml.safe_load(Path(path).read_text())
    if section not in data:
        raise KeyError(f"{path} has no section '{section}'")
    canonical = json.dumps(data[section], sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def sha256_artifact(path: str | Path) -> str:
    file, section = _split(path)
    if section:
        return sha256_section(file, section)
    return sha256_dir(file) if file.is_dir() else sha256_file(file)


def git_commit(repo: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def check_clone(repo: Path, commit: str, allowed_changes: tuple[str, ...] = (),
                *, ignore_filemode: bool = False) -> None:
    """Stop if a clone of another group's code is not at its pinned commit, or has a
    changed or new file other than `allowed_changes`."""
    head = git_commit(Path(repo))
    if head != commit:
        raise RuntimeError(f"Clone {repo} is at commit {head}, not the pinned commit {commit}.")
    # `ignore_filemode` skips changes of executable bits, which do not change content.
    git = ["git", "-c", "core.fileMode=false"] if ignore_filemode else ["git"]
    status = subprocess.run([*git, "-C", str(repo), "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout
    other = [line[3:] for line in status.splitlines() if line[3:] not in allowed_changes]
    if other:
        raise RuntimeError(f"Clone {repo} has changed or new files: {', '.join(other)}")
