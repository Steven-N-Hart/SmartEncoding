"""Supplementary Table 7: detection by lesion size.

It formats two tables and calculates nothing: `by_stratum.tsv` of `aim1.analysis.detection`
(the A0-detected slides, median L, floor, A1 hit and the retention of each arm at
`analysis.lesion_hits.table_fraction`) and, when it exists, `h1b.tsv` of `aim1.analysis.r_stats h1b` (the
coefficients). It writes the LaTeX rows of Supplementary Table 7 to `generated/tab_lesion.tex`.
An arm without predictions, or H1b without `--h1b`, gives a placeholder cell.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_lesion.py --detection $W/analysis/v1/detection [--h1b <dir>/h1b.tsv]
"""
import argparse
from pathlib import Path

import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_lesion.tex"
STRATA = {"macro": r"Macrometastasis ($>2$ mm)", "micro_1-2": "Micrometastasis, 1--2 mm",
          "micro_0.5-1": "Micrometastasis, 0.5--1 mm", "micro_0.2-0.5": "Micrometastasis, 0.2--0.5 mm",
          "itc": r"ITC ($\le 0.2$ mm)"}   # from the largest lesions to the smallest
TBD = r"\tbd"


def cell(x, digits=2) -> str:
    return TBD if pd.isna(x) else f"{x:.{digits}f}"


def coefficient(h1b: pd.DataFrame | None, term: str) -> str:
    if h1b is None:
        return TBD
    r = h1b.set_index("term").loc[term]
    return f"{r['estimate']:.2f} ({r['ci_low']:.2f} to {r['ci_high']:.2f})".replace("-", "$-$")


def table_rows(by_stratum: pd.DataFrame, arms, budget: str, h1b: pd.DataFrame | None = None) -> list[str]:
    s = by_stratum[by_stratum["budget"] == budget].set_index(["size_stratum", "arm"])
    if "A1" not in set(s.index.get_level_values("arm")):
        raise ValueError(f"no A1 rows at {budget}")
    lines = []
    for code, label in STRATA.items():
        a1 = s.loc[(code, "A1")]
        retention = [cell(s.loc[(code, arm), "retention"]) if (code, arm) in s.index else TBD for arm in arms]
        lines.append(" & ".join([label, f"{int(a1['slides'])}", f"{a1['median_L']:g}", cell(a1["floor"]),
                                 cell(a1["hit"]), *retention]) + r"\\")
    lines += [r"\midrule",
              rf"\multicolumn{{{5 + len(arms)}}}{{@{{}}l}}{{H1b coefficients (95\% CI): lesion area "
              rf"{coefficient(h1b, 'log_lesion_area')}; log tissue tiles {coefficient(h1b, 'log_n_tiles')}}}\\"]
    return lines


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detection", required=True, help="the output directory of aim1.analysis.detection")
    parser.add_argument("--h1b", help="h1b.tsv of aim1.analysis.r_stats h1b")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    src = Path(args.detection) / "by_stratum.tsv"
    h1b = pd.read_csv(args.h1b, sep="\t") if args.h1b else None
    budget = seeds.budget(fraction=float(cfg["analysis"]["lesion_hits"]["table_fraction"]))
    lines = table_rows(pd.read_csv(src, sep="\t"), cfg["lesion_detection"]["arms"], budget, h1b)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_lesion.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[src] + ([Path(args.h1b)] if args.h1b else []), config_path=cfg.path,
                     extra={"step": "lesion_table"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
