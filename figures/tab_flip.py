"""Supplementary Table 5: flip rate and loss by task.

It formats `cells.tsv` (`aim1.analysis.cells`) and `flip_summary.tsv` (`aim1.analysis.flip_summary`)
and calculates nothing. For each trained task, uniform random (A1) at e*_t at the fractions of
`--fractions` (5, 10 and 20 %, the columns of the table): the flip rate F and Δ. The last rows give the
Spearman correlations and the AUROC of `flip_summary.tsv`, which pool every arm, encoder and budget.
It writes the LaTeX rows of Supplementary Table 5 to `generated/tab_flip.tex`.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_flip.py --summary $W/analysis/v1/flip_summary/flip_summary.tsv
"""
import argparse
from pathlib import Path

import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance
from tab_primary import TASK_NAMES, num

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_flip.tex"


def table_rows(cells: pd.DataFrame, e_star: pd.DataFrame, summary: pd.DataFrame, fractions) -> list[str]:
    names = [seeds.budget(fraction=f) for f in fractions]
    star = dict(zip(e_star["task"], e_star["encoder"]))
    a1 = cells[(cells["arm"] == "A1") & (cells["regime"] == "primary")]
    out = []
    for task in TASK_NAMES:
        if task not in star:
            continue
        mine = a1[(a1["task"] == task) & (a1["encoder"] == star[task])].set_index("budget")
        if not set(names) <= set(mine.index):
            continue   # a task without cells (R1, R2: no model is trained)
        out.append(" & ".join([f"{task} {TASK_NAMES[task]}"] + [num(mine.loc[b, "flip_rate"]) for b in names]
                              + [num(mine.loc[b, "delta"]) for b in names]) + r"\\")
    s = summary.set_index("row")
    out += [r"\midrule",
            rf"\multicolumn{{7}}{{@{{}}l}}{{Spearman correlation of $F$ and $\Delta$ within family: {num(s.loc['within', 'spearman'], 2)}; "
            rf"across families: {num(s.loc['across', 'spearman'], 2)}}}\\",
            rf"\multicolumn{{7}}{{@{{}}l}}{{AUROC of $F$ for predicting non-inferiority: {num(s.loc['auroc', 'auroc'], 2)}}}\\"]
    return out


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", default=str(cfg.output("analysis") / "cells" / "cells.tsv"))
    parser.add_argument("--summary", required=True, help="flip_summary.tsv of aim1.analysis.flip_summary")
    parser.add_argument("--e-star", default=str(cfg.output("a0") / "e_star.tsv"))
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    cells, e_star, summary = (pd.read_csv(p, sep="\t") for p in (args.cells, args.e_star, args.summary))
    lines = table_rows(cells, e_star, summary, args.fractions)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_flip.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[args.cells, args.e_star, args.summary], config_path=cfg.path, extra={"step": "flip_summary"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
