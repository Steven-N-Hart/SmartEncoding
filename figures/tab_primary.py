"""Table 2 and Supplementary Table 13: the primary result on TCGA-BRCA
and CAMELYON, and on the external cohorts.

It formats four tables and calculates nothing: `primary_table.tsv` (`aim1.analysis.primary`),
`retrieval_table.tsv` and `h1a.tsv` (`aim1.analysis.retrieval_delta`, which counts H1a over the
rows of both) and `external_primary.tsv` (`aim1.analysis.external_primary`). It writes the
LaTeX rows of Table 2 to `generated/tab_primary.tex` and the external rows (Supplementary Table 13)
to `generated/tab_external.tex`. An external pair has Yes or No
in the NI column only if it has power of 0.8 or more (`verdict` of `external_primary.tsv`); the other
pairs have "est." (an estimate).

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_primary.py
(`--primary`, `--retrieval`, `--h1a`, `--external`, `--out` and `--out-external` give other tables, for a test.)
"""
import argparse
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_primary.tex"
OUT_EXTERNAL = OUT.with_name("tab_external.tex")
COHORT_NAMES = {"bcnb": "BCNB", "cptac_brca": "CPTAC-BRCA", "herohe": "HEROHE"}
NI_TEXT = {"non-inferior": "Yes", "not shown": "No", "estimate": "est."}

TASK_NAMES = {"T1": "Ductal vs lobular", "T2": "ER", "T3": "PR", "T4": "HER2", "T5": "PAM50",
              "T6": r"\textit{TP53}", "T7": r"\textit{PIK3CA}", "T8": r"\textit{CDH1}", "T9": "HRD high",
              "T10": "Leukocyte fraction", "T11": "Nodal status", "R1": "Histotype retrieval",
              "R2": "PAM50 retrieval", "F1": "Node metastasis", "F2": "Micrometastasis or ITC"}
ENCODER_NAMES = {"virchow2": "Virchow2", "uni_v2": "UNI2-h", "gigapath": "Prov-GigaPath",
                 "gigapath-flash": "GigaPath-Flash", "conch_v15": "CONCH v1.5",
                 "ctranspath": "CTransPath-CHIEF"}   # as in fig_design.py


def num(x: float, digits: int = 3) -> str:
    """A number with a LaTeX minus; a value that rounds to zero has no sign."""
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def ci(x: float, low: float, high: float) -> str:
    return f"{num(x)} [{num(low)}, {num(high)}]"


def row(r) -> str:
    """One task: a row of numbers, and e*_t in a second row below the name, so that the table fits the text width."""
    encoder = ENCODER_NAMES[r.encoder] + (", mean" if r.aggregator == "mean" else "")
    sd = "--" if pd.isna(r.a0_sd_seed) else num(r.a0_sd_seed)
    cells = [f"{r.task} {TASK_NAMES[r.task]}", ci(r.m_a0, r.a0_low, r.a0_high), num(r.m_sparse),
             ci(r.delta, r.delta_low, r.delta_high), "Yes" if r.ni else "No", sd, num(r.flip_rate)]
    return " & ".join(cells) + r"\\" + "\n" + rf"\quad\textit{{{encoder}}} & & & & & & \\[1pt]"


def external_row(r) -> str:
    """One task of a cohort, with the patients scored and the power, and e*_t in a second row as in `row`.
    A pair without a verdict has `est.`."""
    encoder = ENCODER_NAMES[r.encoder] + (", mean" if r.aggregator == "mean" else "")
    sd = "--" if pd.isna(r.a0_sd_seed) else num(r.a0_sd_seed)
    cells = [f"{r.task} {TASK_NAMES[r.task]}", f"{int(r.n_patients)}",
             ci(r.m_a0, r.a0_low, r.a0_high), num(r.m_sparse), ci(r.delta, r.delta_low, r.delta_high),
             num(r.power, 2), NI_TEXT[r.verdict], sd, num(r.flip_rate)]
    return " & ".join(cells) + r"\\" + "\n" + rf"\quad\textit{{{encoder}}} & & & & & & & & \\[1pt]"


def external_rows(external: pd.DataFrame) -> list[str]:
    """For each cohort, a heading and its tasks in order."""
    if set(external["split"]) != {"external"}:
        raise ValueError("The external rows report the external split only")
    if external.duplicated(["task", "cohort"]).any() or not set(external["verdict"]) <= set(NI_TEXT):
        raise ValueError("The external rows need one row for each task and cohort, and a known verdict")
    order = external.assign(n=external["task"].str[1:].astype(int)).sort_values(["cohort", "n"])
    out = []
    for cohort, rows in order.groupby("cohort", sort=True):
        out.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{COHORT_NAMES[cohort]}}}}}\\")
        out += [external_row(r) for r in rows.itertuples()]
    return out


def table_rows(primary: pd.DataFrame, retrieval: pd.DataFrame, h1a: pd.Series, cfg) -> list[str]:
    """The task rows of H1a, its count, and the focal rows."""
    rows = pd.concat([primary, retrieval], ignore_index=True).set_index("task", drop=False)
    if set(rows["split"]) != {"outer_test"}:
        raise ValueError("Table 2 reports the outer-test split only")
    tissue_wide = list(cfg["analysis"]["h1a"]["tissue_wide"])
    missing = [t for t in tissue_wide if t not in rows.index]
    if missing or int(h1a["n_missing"]) != 0:
        raise ValueError(f"tasks without a row: {missing or h1a['missing']}")
    focal = [t for t in rows.index if t not in tissue_wide]
    verdict = "holds" if h1a["verdict"] == "holds" else "is refuted"
    out = [row(rows.loc[t]) for t in tissue_wide]
    out += [r"\midrule",
            rf"\multicolumn{{7}}{{@{{}}l}}{{Tissue-wide tasks non-inferior: {int(h1a['n_ni'])} of {int(h1a['n_tasks'])}. "
            rf"H1a {verdict} ({int(h1a['required'])} needed).}}\\",
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\textit{Focal tasks, CAMELYON16 and CAMELYON17 (not part of H1a)}}\\"]
    out += [row(rows.loc[t]) for t in sorted(focal, key=lambda t: int(t[1:]))]
    return out


def main(argv=None):
    cfg = load_config()
    base = cfg.output("analysis")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", default=str(base / "primary" / "primary_table.tsv"))
    parser.add_argument("--retrieval", default=str(base / "retrieval_delta" / "retrieval_table.tsv"))
    parser.add_argument("--h1a", default=str(base / "retrieval_delta" / "h1a.tsv"))
    parser.add_argument("--external", default=str(base / "external_primary_v2" / "external_primary.tsv"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--out-external", default=str(OUT_EXTERNAL))
    args = parser.parse_args(argv)
    primary, retrieval, h1a, external = (pd.read_csv(p, sep="\t") for p in
                                         (args.primary, args.retrieval, args.h1a, args.external))
    for path, lines, inputs, step in ((Path(args.out), table_rows(primary, retrieval, h1a.iloc[0], cfg),
                                       [args.primary, args.retrieval, args.h1a], "primary_table"),
                                      (Path(args.out_external), external_rows(external), [args.external], "external_primary")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("% Written by figures/tab_primary.py. Do not edit.\n" + "\n".join(lines) + "\n")
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra={"step": step})
        print("\n".join(lines))
        print("wrote", path)


if __name__ == "__main__":
    main()
