"""The minimum non-inferior budget b* (Supplementary Table 6).

b* is the smallest budget of the grid at which the arm is non-inferior, and non-inferior at
every larger budget of the grid (`analysis.bstar_rule`). A single pass below a failed budget
does not count. If the arm is not non-inferior at the largest budget, b* does not exist
(">50 %" in the table). The primary b* uses the fraction grid; a b* on the count grid is
supplementary.

`b_star` takes one row for each budget of one task, arm, encoder and regime, with the
budget value, the verdict `ni` and the median tile count (`aim1.analysis.delta`).
"""
from __future__ import annotations

import pandas as pd


def b_star(rows: pd.DataFrame, grid) -> dict:
    """grid: the budget values of the grid (`budgets.fractions` or `budgets.counts`)."""
    grid = sorted(float(b) for b in grid)
    rows = rows.assign(budget_value=rows["budget_value"].astype(float))
    if rows["budget_value"].duplicated().any():
        raise ValueError("a budget has two rows")
    if sorted(rows["budget_value"]) != grid:
        raise ValueError(f"the rows do not cover the grid {grid}: {sorted(rows['budget_value'])}")
    rows = rows.sort_values("budget_value")
    best = None
    for _, row in rows[::-1].iterrows():
        if not bool(row["ni"]):
            break
        best = row
    if best is None:
        return {"b_star": None, "b_star_median_tiles": None}
    return {"b_star": float(best["budget_value"]), "b_star_median_tiles": float(best["median_tiles"])}
