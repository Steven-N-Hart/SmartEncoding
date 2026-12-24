"""The flip analyses (Supplementary Note 1, "Decision flips and loss"; Supplementary
Table 5 and Supplementary Fig. 3). Does the flip rate F track Δ, within and across task families?

Run from the root of the repository, after `source configs/env.sh`, on the table of
`aim1.analysis.cells`:

    uv run python -m aim1.analysis.flip_summary --cells $W/analysis/v1/cells/cells.tsv \\
        --out $W/analysis/v1/flip_summary

The cells are every task, arm, encoder, budget and regime of the table; the family of a task is
`analysis.families` (main text, Table 1).

- Within family: the Spearman correlation of F and Δ over the cells of each family. A family with
  fewer than three cells, or with a constant F or Δ, has none. The summary is the mean over the
  families, weighted by their number of cells.
- Across families: the Spearman correlation of the family medians of F and Δ.
- The AUROC of F for non-inferiority: the cells that are non-inferior (`ni`) against the others, with
  -F as the score, so that an AUROC above 0.5 means that a low flip rate goes with non-inferiority.

`flip_summary.tsv` has one row for each family and the rows `within`, `across` and `auroc`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aim1.analysis.metrics import auroc
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output


def spearman(x, y) -> float:
    """The Spearman correlation, or NaN with fewer than three cells or a constant input."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def flip_summary(cfg, cells: pd.DataFrame) -> pd.DataFrame:
    """One row for each family, then the within-family summary, the across-family correlation and the AUROC."""
    families = cfg["analysis"]["families"]
    unknown = sorted(set(cells["task"]) - set(families))
    if unknown:
        raise ValueError(f"no family for the tasks {unknown} (analysis.families)")
    cells = cells.assign(family=cells["task"].map(families))
    rows = []
    for family, part in cells.groupby("family", sort=True):
        rows.append({"row": family, "cells": len(part), "spearman": spearman(part["flip_rate"], part["delta"]),
                     "median_flip_rate": float(part["flip_rate"].median()), "median_delta": float(part["delta"].median())})
    fam = pd.DataFrame(rows)
    ok = fam["spearman"].notna()
    within = float(np.average(fam.loc[ok, "spearman"], weights=fam.loc[ok, "cells"])) if ok.any() else float("nan")
    summary = [{"row": "within", "cells": int(fam.loc[ok, "cells"].sum()), "spearman": within},
               {"row": "across", "cells": len(fam), "spearman": spearman(fam["median_flip_rate"], fam["median_delta"])},
               {"row": "auroc", "cells": len(cells), "auroc": auroc(cells["ni"].astype(int), -cells["flip_rate"])}]
    return pd.concat([fam, pd.DataFrame(summary)], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", required=True, help="cells.tsv of aim1.analysis.cells")
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.cells)
    table = flip_summary(cfg, pd.read_csv(path, sep="\t"))
    out.mkdir(parents=True)
    table.to_csv(out / "flip_summary.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "flip_summary.tsv", inputs=[path], config_path=cfg.path, extra={"step": "flip_summary"})
    print(table.round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
