"""Supplementary Table 8: selection versus finding tumor.

It formats `cells.tsv` (`aim1.analysis.cells`), `contrasts.tsv` (`aim1.analysis.contrasts`) and `eagle.tsv`
(`aim1.analysis.eagle_pooled`) and calculates nothing. Top block: the mean of Δ over the tasks of each family (morphology T1, tumor-intrinsic
T2 to T9, focal F1 and F2) for each arm at e*_t at the count budgets of `analysis.contrasts.budgets`.
Bottom block: the paired contrasts pooled over `analysis.contrasts.pooled_tasks`, with the 95 % interval, one cell for
each budget (three columns wide), the interval below the value. The EAGLE row of the top block is EAGLE minus A0 of
Virchow2 (not A0 at e*_t) for the same three families, and the last block gives it with its interval for the
tumor-intrinsic and the focal tasks.
It writes the LaTeX rows of Supplementary Table 8 to `generated/tab_tumor.tex`.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_tumor.py --contrasts $W/analysis/v1/contrasts/contrasts.tsv \\
        --eagle $W/analysis/v1/eagle_pooled/eagle.tsv
"""
import argparse
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from tab_primary import num

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_tumor.tex"
ARMS = {"A1": "Uniform random", "A2": "Stratified random", "A3": "Cluster sampling", "A4": "Tumor-restricted",
        "A5": "CHIEF attention", "A6": "Oracle", "A7": "CARE regions"}
FAMILIES = {"morphology": ["T1"], "tumor": [f"T{i}" for i in range(2, 10)], "focal": ["F1", "F2"]}


def family_means(cells: pd.DataFrame, e_star: pd.DataFrame, budgets) -> pd.DataFrame:
    """Mean of Δ over the tasks of each family, for each arm at e*_t and each budget."""
    star = set(zip(e_star["task"], e_star["encoder"]))
    mine = cells[(cells["regime"] == "primary") & cells["budget"].isin(budgets)]
    mine = mine[[(t, e) in star for t, e in zip(mine["task"], mine["encoder"])]]
    out = {}
    for family, tasks in FAMILIES.items():
        part = mine[mine["task"].isin(tasks)]
        if part.groupby(["arm", "budget"])["task"].nunique().ne(len(tasks)).any():
            raise ValueError(f"a cell of family {family} is missing")
        out[family] = part.groupby(["arm", "budget"])["delta"].mean()
    return pd.DataFrame(out)


def eagle_family_rows(eagle: pd.DataFrame) -> dict[str, pd.Series]:
    """The EAGLE row of each family: T1 for morphology, the pooled row for the tumor-intrinsic and focal tasks."""
    by_task = eagle.set_index("task")
    return {"morphology": by_task.loc["T1"], "tumor": by_task.loc["pooled"], "focal": by_task.loc["pooled_focal"]}


def table_rows(cells, e_star, contrasts, budgets, eagle, pooled_label="pooled") -> list[str]:
    means = family_means(cells, e_star, budgets)
    rows = [" & ".join([f"{a} {name}"] + [num(means.loc[(a, b), f]) for f in FAMILIES for b in budgets]) + r"\\"
            for a, name in ARMS.items()]
    family = eagle_family_rows(eagle)
    rows.append(r"EAGLE (25 tiles) & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{num(family[f]['diff'])}}}" for f in FAMILIES) + r"\\")
    rows.append(r"\midrule")
    heading = ", ".join(b[1:] for b in budgets[:-1]) + " and " + budgets[-1][1:]
    rows.append(r"\multicolumn{10}{@{}l}{\textit{Contrasts, mean over T2--T9, at " + heading + r" tiles (each across three columns)}}\\")
    pooled = contrasts[contrasts["task"] == pooled_label].set_index(["contrast", "budget"])
    for a, b in [("A5", "A1"), ("A5", "A4"), ("A7", "A4"), ("A6", "A4"), ("A2", "A1"), ("A3", "A1")]:
        r3 = [pooled.loc[(f"{a}-{b}", bud)] for bud in budgets]
        rows.append(rf"{a} $-$ {b} & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{num(r['diff'])}}}" for r in r3) + r"\\[-1pt]")
        rows.append(" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{[{num(r['diff_low'])}, {num(r['diff_high'])}]}}" for r in r3)
                    + r"\\[2pt]")
    rows.append(r"\multicolumn{10}{@{}l}{\textit{EAGLE (25 tiles) minus A0 of Virchow2, mean over T2--T9 and over F1 and F2}}\\")
    for label, row in (("Tumor-intrinsic", family["tumor"]), ("Focal", family["focal"])):
        rows.append(rf"{label} & \multicolumn{{9}}{{c}}{{{num(row['diff'])}}}" + r"\\[-1pt]")
        rows.append(rf" & \multicolumn{{9}}{{c}}{{[{num(row['diff_low'])}, {num(row['diff_high'])}]}}" + r"\\[2pt]")
    return rows


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
    parser.add_argument("--contrasts", required=True, help="contrasts.tsv of aim1.analysis.contrasts")
    parser.add_argument("--eagle", required=True, help="eagle.tsv of aim1.analysis.eagle_pooled")
    parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    cells, e_star, contrasts, eagle = (pd.read_csv(p, sep="\t")
                                       for p in (args.cells, args.e_star, args.contrasts, args.eagle))
    lines = table_rows(cells, e_star, contrasts, list(cfg["analysis"]["contrasts"]["budgets"]), eagle)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_tumor.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[args.cells, args.e_star, args.contrasts, args.eagle], config_path=cfg.path,
                     extra={"step": "tumor_selection_table"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
