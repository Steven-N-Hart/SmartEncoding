"""Supplementary Table 6: the minimum non-inferior budget b*.

It formats `cells.tsv` (`aim1.analysis.cells`) with `aim1.analysis.bstar.b_star` and calculates nothing
else. For each task and arm, the cells at e*_t (`e_star.tsv`) on the fraction grid (`budgets.fractions`) of
the primary regime. Entries give the fraction, with the median tile count of that budget in parentheses below it.
A median row (the fraction only) is the median of the tasks' b*, where a task with no b* counts as larger than every budget.
It writes the LaTeX rows of Supplementary Table 6 to `generated/tab_bstar.tex`.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_bstar.py
(`--cells`, `--e-star` and `--out` give other tables, for a test.)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.bstar import b_star
from aim1.config import load_config
from aim1.provenance import write_provenance
from tab_primary import TASK_NAMES

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_bstar.tex"
ARMS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
NEVER = r"$>$50\%"


def entry(b: dict) -> str:
    if b["b_star"] is None:
        return NEVER
    return rf"{b['b_star']:.0%}".replace("%", r"\%")


def tiles(b: dict) -> str:
    return "" if b["b_star"] is None else f"({b['b_star_median_tiles']:,.0f})"


def median_entry(bs: list[dict]) -> str:
    """The median fraction over tasks; a task without b* is larger than every budget."""
    values = sorted(np.inf if b["b_star"] is None else b["b_star"] for b in bs)
    mid = (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2   # an even count averages the middle two
    return NEVER if not np.isfinite(mid) else f"{100 * mid:g}" + r"\%"


def table_rows(cells: pd.DataFrame, e_star: pd.DataFrame, grid) -> tuple[list[str], dict]:
    star = dict(zip(e_star["task"], e_star["encoder"]))
    cells = cells[(cells["regime"] == "primary") & cells["budget"].str.startswith("f")]
    cells = cells.assign(budget_value=cells["budget"].str[1:].astype(float))
    found = {}
    for task, encoder in star.items():
        mine = cells[(cells["task"] == task) & (cells["encoder"] == encoder)]
        for arm in ARMS:
            rows = mine[mine["arm"] == arm]
            if len(rows):
                found[task, arm] = b_star(rows, grid)
    tasks = [t for t in TASK_NAMES if t in star and (t, "A1") in found]
    rows = []
    for t in tasks:   # the fraction, and the median tile count in a second row below it
        rows.append(" & ".join([f"{t} {TASK_NAMES[t]}"] + [entry(found[t, a]) if (t, a) in found else r"\tbd" for a in ARMS]) + r"\\[-1pt]")
        rows.append(" & ".join([""] + [tiles(found[t, a]) if (t, a) in found else "" for a in ARMS]) + r"\\[2pt]")
    medians = []
    for label, group in [("Median, tissue-wide", [t for t in tasks if t.startswith("T")]),
                         ("Median, focal", [t for t in tasks if t.startswith("F")])]:
        medians.append(" & ".join([label] + [median_entry([found[t, a] for t in group]) if all((t, a) in found for t in group)
                                             else r"\tbd" for a in ARMS]) + r"\\")
    return rows + [r"\midrule"] + medians, found


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
    parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    cells, e_star = pd.read_csv(args.cells, sep="\t"), pd.read_csv(args.e_star, sep="\t")
    lines, found = table_rows(cells, e_star, cfg["budgets"]["fractions"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_bstar.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[args.cells, args.e_star], config_path=cfg.path, extra={"step": "bstar_table"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
