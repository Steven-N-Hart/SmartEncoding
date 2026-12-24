"""The seed rule.

Every random draw of the study takes its seed from a key string:

    purpose|cohort|bag|grid|arm|budget|draw|epoch|seed_index

The seed is the first 8 bytes of the SHA-256 hash of the key in UTF-8, read as
an unsigned big-endian integer. An empty field is written as `-`, an integer
without leading zeros, and a budget as `f0.1000` (fraction, four decimals) or
`c128` (count); `budget()` writes it. A draw then does not depend on the order
in which the steps run. Use `rng()` for draws, and never a global random state.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

FIELDS = ("cohort", "bag", "grid", "arm", "budget", "draw", "epoch", "seed_index")
_BUDGET = re.compile(r"^(f\d+\.\d{4}|c\d+)$")


def budget(fraction: float | None = None, count: int | None = None) -> str:
    """The budget field: `f0.1000` for a fraction of N, `c128` for a tile count."""
    if (fraction is None) == (count is None):
        raise ValueError("Give a fraction or a count, not both or neither.")
    return f"f{fraction:.4f}" if fraction is not None else f"c{int(count)}"


def _field(name: str, value) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Field {name} must be text or an integer, not {value!r}.")
    text = str(value)
    if "|" in text:
        raise ValueError(f"Field {name} must not contain '|': {text!r}.")
    if name == "budget" and not _BUDGET.match(text):
        raise ValueError(f"Write the budget with seeds.budget(), not {text!r}.")
    return text


def key(purpose: str, **fields) -> str:
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unknown seed field: {', '.join(sorted(unknown))}")
    return "|".join([_field("purpose", purpose), *(_field(f, fields.get(f)) for f in FIELDS)])


def seed(purpose: str, **fields) -> int:
    digest = hashlib.sha256(key(purpose, **fields).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def rng(purpose: str, **fields) -> np.random.Generator:
    """A generator of its own for one draw, seeded by the rule."""
    return np.random.default_rng(seed(purpose, **fields))
