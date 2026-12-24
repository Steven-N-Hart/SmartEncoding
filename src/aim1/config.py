"""Read configs/aim1.yaml, the one file that holds every constant.

`load_config` stops with an error if an output path is not below the data root $D.
Source configs/env.sh before you run any code of this repository.
"""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "aim1.yaml"

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(Exception):
    """An output path is not below the data root, or a variable is not set."""


@dataclass(frozen=True)
class Config:
    data: dict
    path: Path
    sha256: str

    def __getitem__(self, key):
        return self.data[key]

    @property
    def data_root(self) -> Path:
        return Path(self.data["paths"]["data_root"])

    def output(self, name: str) -> Path:
        return Path(self.data["paths"]["outputs"][name])

    def repo_path(self, name: str) -> Path:
        """A directory of this repository named in `paths.repo` (fixed inputs, generated tables)."""
        return REPO_ROOT / self.data["paths"]["repo"][name]


def _expand(value, env: Mapping[str, str]):
    if isinstance(value, dict):
        return {k: _expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    if isinstance(value, str):
        def replace(match):
            name = match.group(1)
            if name not in env:
                raise ConfigError(f"${{{name}}} is not set. Source configs/env.sh first.")
            return env[name]
        return _VARIABLE.sub(replace, value)
    return value


def _below(path: str | Path, root: Path) -> bool:
    return Path(path).resolve().is_relative_to(root.resolve())


def load_config(path: str | Path | None = None, env: Mapping[str, str] | None = None) -> Config:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    env = os.environ if env is None else env
    raw = path.read_bytes()
    data = _expand(yaml.safe_load(raw), env)

    data_root = Path(data["paths"]["data_root"])
    for name, out in data["paths"]["outputs"].items():
        if not _below(out, data_root):
            raise ConfigError(f"Output '{name}' ({out}) is not below {data_root}.")

    return Config(data=data, path=path, sha256=hashlib.sha256(raw).hexdigest())
