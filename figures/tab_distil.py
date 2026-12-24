"""Supplementary Table 10: distillation and selection.

It formats `distil.tsv` (`aim1.analysis.distil`), the row `task = mean` at `analysis.distillation.table_fraction`,
and calculates nothing. The optional --timing table is tab_distil_timing.tsv from timing_displays.py:
encoder-stage ms per actual selected tile and time relative to the exhaustive teacher, at the table's
fraction budget on the warm TCGA sweep slides. Without it, these columns stay empty. It writes the LaTeX
rows of Supplementary Table 10 to `generated/tab_distil.tex`. Synthetic timing is rejected.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_distil.py --distil $W/analysis/v1/distil/distil.tsv
"""
import argparse
from pathlib import Path

import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance
from tab_primary import num

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_distil.tex"
TBD = r"\tbd"


def stacked(role: str, encoder: str, values: list) -> list[str]:
    """A row of values and, below it, their intervals (a value is (x, low, high), a string or None)."""
    top, low = [role, encoder], ["", ""]
    for v in values:
        if isinstance(v, tuple):
            top.append(num(v[0]))
            low.append(f"[{num(v[1])}, {num(v[2])}]")
        else:
            top.append(v)
            low.append("")
    return [" & ".join(top) + r"\\[-1pt]", " & ".join(low) + r"\\[2pt]"]


def table_rows(distil: pd.DataFrame, budget: str, timing: pd.DataFrame | None = None) -> list[str]:
    r = distil[(distil["task"] == "mean") & (distil["budget"] == budget)].iloc[0]
    v = lambda k: (r[k], r[f"{k}_low"], r[f"{k}_high"])
    def times(role):
        if timing is None:
            return TBD, TBD
        row = timing.loc[timing["role"] == role]
        if len(row) != 1 or row[["ms_per_tile", "time_ratio"]].isna().any().any():
            raise ValueError(f"Expected one complete timing row for {role}")
        return num(float(row.iloc[0]["ms_per_tile"])), num(float(row.iloc[0]["time_ratio"]))
    t_ms, t_ratio = times("Teacher")
    s_ms, s_ratio = times("Student")
    teacher = stacked("Teacher", "Prov-GigaPath", [t_ms, "0", v("d_teacher"), v("d_teacher"), "--", t_ratio])
    student = stacked("Student", "GigaPath-Flash", [s_ms, v("d_student_all"), v("d_student"), v("d_student_own"),
                                                     v("interaction"), s_ratio])
    return teacher + student


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distil", required=True, help="distil.tsv of aim1.analysis.distil")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--timing", help="tab_distil_timing.tsv from timing_displays.py (optional)")
    args = parser.parse_args(argv)
    distil = pd.read_csv(args.distil, sep="\t")
    budget = seeds.budget(fraction=float(cfg["analysis"]["distillation"]["table_fraction"]))
    timing = pd.read_csv(args.timing, sep="\t") if args.timing else None
    if timing is not None and "synthetic" in timing and timing.synthetic.astype(str).str.lower().eq("true").any():
        raise ValueError("Synthetic timing data cannot be used by the manuscript table command; use timing_displays --synthetic")
    lines = table_rows(distil, budget, timing)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_distil.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[args.distil] + ([args.timing] if args.timing else []),
                     config_path=cfg.path, extra={"step": "distillation_table"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
