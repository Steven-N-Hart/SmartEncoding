"""The budgets of a bag. Every analysis uses these functions.

A bag is a patient for TCGA-BRCA and CPTAC-BRCA and a slide for the other cohorts
(`design_choices.bag_unit`). N is the number of tiles of all the slides of a
bag on one grid, so each grid of a bag has its own N.

- Fraction budget phi (`budgets.fractions`): b = ceil(phi N). The product is
  rounded first, so 0.1 * 10 gives 1.
- Count budget c (`budgets.counts`): b = min(c, N).

The name of a budget is the budget field of the seed rule (`seeds.budget()`), for
example `f0.0100` or `c128`.

    from aim1.select.budgets import bag_budgets, bag_slides
    bag_budgets(n, cfg["budgets"])     # [("f0.0100", b), ..., ("c1024", b)]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aim1 import seeds

UNIT_COLUMNS = {"patient": "patient_id", "slide": "slide_id"}


def budget_tiles(n: int, fractions) -> np.ndarray:
    """b = ceil(phi * N). The product is rounded first, so 0.1 * 10 gives 1."""
    return np.ceil(np.round(np.asarray(fractions, dtype=float) * n, 9)).astype(int)


def count_tiles(n: int, counts) -> np.ndarray:
    """b = min(c, N): a count above N gives N."""
    return np.minimum(np.asarray(counts, dtype=int), int(n))


def bag_budgets(n: int, budgets: dict) -> list[tuple[str, int]]:
    """The name and b of each budget of a bag with N tiles: the fractions, then the counts."""
    fractions, counts = list(budgets["fractions"]), [int(c) for c in budgets["counts"]]
    return ([(seeds.budget(fraction=f), int(b)) for f, b in zip(fractions, budget_tiles(n, fractions))]
            + [(seeds.budget(count=c), int(b)) for c, b in zip(counts, count_tiles(n, counts))])


def bag_slides(slides: pd.DataFrame, unit: str) -> dict[str, list[str]]:
    """The slides of each bag, with the bags and the slides of a bag in sorted order.
    `slides` has the manifest columns slide_id and patient_id."""
    if unit not in UNIT_COLUMNS:
        raise ValueError(f"unknown bag unit {unit!r}; use one of {sorted(UNIT_COLUMNS)}")
    bag = slides[UNIT_COLUMNS[unit]].astype(str)
    table = pd.DataFrame({"bag": bag, "slide": slides["slide_id"].astype(str)}).sort_values(["bag", "slide"])
    return {b: list(s) for b, s in table.groupby("bag", sort=True)["slide"]}
