"""The flip analyses of `aim1.analysis.flip_summary` for the tissue-wide tasks and for the focal tasks separately
(Supplementary Note 1, "Decision flips and loss"; Supplementary Table 5).

The focal tasks lose far more than the margin and flip many decisions, so over all cells they can carry the
association of F with non-inferiority. Run from the root of the repository, after `source configs/env.sh`, on the
table of `aim1.analysis.cells`:

    uv run python -m aim1.analysis.flip_split --cells $W/analysis/v1/cells/cells.tsv \\
        --out $W/analysis/v1/flip_split

The focal family is `focal` in `analysis.families`. `flip_split.tsv` has the rows of `flip_summary.tsv` for each
part (`all`, `tissue_wide`, `focal`; the part is the column `part`), and `ni_cells`, the number of cells that are
non-inferior in the part, because an AUROC needs cells of both kinds. The AUROC of a family row is that of the
cells of the family alone, so that it does not include the differences in F between families; it is NaN when the
family has no cell of one kind.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.analysis.flip_summary import flip_summary
from aim1.analysis.metrics import auroc
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

FOCAL = "focal"


def flip_split(cfg, cells: pd.DataFrame) -> pd.DataFrame:
    """The flip summary of all cells, of the cells outside the focal family and of the focal cells."""
    focal = cells["task"].map(cfg["analysis"]["families"]) == FOCAL
    parts = {"all": cells, "tissue_wide": cells[~focal], "focal": cells[focal]}
    tables = []
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"no cells in the part {name}")
        table = flip_summary(cfg, part)
        family = part["task"].map(cfg["analysis"]["families"])
        for f in family.unique():
            cells_f = part[family == f]
            if 0 < cells_f["ni"].sum() < len(cells_f):
                table.loc[table["row"] == f, "auroc"] = auroc(cells_f["ni"].astype(int), -cells_f["flip_rate"])
            else:
                table.loc[table["row"] == f, "auroc"] = np.nan
        tables.append(table.assign(part=name, ni_cells=int(part["ni"].sum()), all_cells=len(part)))
    return pd.concat(tables, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", required=True, help="cells.tsv of aim1.analysis.cells")
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    path = Path(args.cells)
    table = flip_split(cfg, pd.read_csv(path, sep="\t"))
    out.mkdir(parents=True)
    table.to_csv(out / "flip_split.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "flip_split.tsv", inputs=[path], config_path=cfg.path, extra={"step": "flip_split"})
    print(table.round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
