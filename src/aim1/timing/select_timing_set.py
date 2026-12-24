"""The timing set and its sweep subset.

Run from the root of the repository, after `source configs/env.sh`, when the tile statistics
and the slide exclusions tables exist:

    uv run python -m aim1.timing.select_timing_set

The usable slides are the TCGA-BRCA, CAMELYON16 and CAMELYON17 slides of the tile
statistics table that the exclusions table does not exclude. If one of these slides still
waits for review in the exclusions table, the draw stops.

- TCGA-BRCA: the quartiles of the tissue area (`tissue_mm2`) of the usable slides give
  four strata, `q1` (smallest) to `q4`. `timing.set.tcga_per_quartile` slides are drawn
  from each.
- CAMELYON: `timing.set.camelyon` slides are drawn from the usable CAMELYON16 and
  CAMELYON17 slides together (stratum `camelyon`).
- The sweep subset is drawn from the timing slides of each stratum:
  `sweep_tcga_per_quartile` from each quartile and `sweep_camelyon` from CAMELYON.

Each stratum has its own seed (`aim1.seeds`): purpose `timing_set` or `sweep_subset`,
cohort `tcga_brca` or `camelyon`, and the quartile in the bag field. The slides are
sorted before each draw, so the draw does not depend on the row order of the inputs.

Output: `paths.outputs.timing`/timing_set.tsv (cohort, slide_id, stratum, tissue_mm2,
sweep_subset), with provenance. An existing output is not replaced.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

TCGA = "tcga_brca"
CAMELYON = ("camelyon16", "camelyon17")
EXCLUDED, WAITING, KEPT = "excluded", "manual_review", "kept"   # the status values of the exclusions table
COLUMNS = ["cohort", "slide_id", "stratum", "tissue_mm2", "sweep_subset"]


def tissue_quartiles(areas: pd.Series) -> pd.Series:
    """The tissue-area quartile of each slide, `q1` (smallest) to `q4`."""
    return pd.qcut(areas, 4, labels=["q1", "q2", "q3", "q4"]).astype(str)


def usable_slides(stats: pd.DataFrame, exclusions: pd.DataFrame) -> pd.DataFrame:
    """The TCGA-BRCA and CAMELYON slides that the exclusions table keeps."""
    cohorts = {TCGA, *CAMELYON}
    stats = stats[stats["cohort"].isin(cohorts)].assign(slide_id=lambda t: t["slide_id"].astype(str))
    ex = exclusions[exclusions["cohort"].isin(cohorts)]
    unknown = set(ex["status"]) - {EXCLUDED, WAITING, KEPT}
    if unknown:
        raise ValueError(f"Unknown exclusion status: {', '.join(sorted(map(str, unknown)))}")
    waiting = ex[ex["status"] == WAITING]
    if len(waiting):
        names = ", ".join(f"{r.cohort} {r.slide_id}" for r in waiting.itertuples())
        raise ValueError(f"The exclusions table is not final: {len(waiting)} slides wait for review ({names})")
    ex = ex[ex["status"] == EXCLUDED]
    dropped = set(zip(ex["cohort"], ex["slide_id"].astype(str)))
    kept = stats[[key not in dropped for key in zip(stats["cohort"], stats["slide_id"])]]
    no_area = kept[kept["tissue_mm2"].isna()]
    if len(no_area):
        names = ", ".join(f"{r.cohort} {r.slide_id}" for r in no_area.itertuples())
        raise ValueError(f"{len(no_area)} usable slides have no tissue area: {names}")
    return kept


def draw(slides: pd.DataFrame, k: int, purpose: str, cohort: str, stratum: str | None) -> pd.DataFrame:
    """k slides without replacement, with the seed of this purpose and stratum."""
    slides = slides.sort_values(["cohort", "slide_id"])
    if len(slides) < k:
        raise ValueError(f"{cohort} {stratum or ''}: {len(slides)} usable slides, {k} wanted")
    picked = seeds.rng(purpose, cohort=cohort, bag=stratum).choice(len(slides), size=k, replace=False)
    return slides.iloc[np.sort(picked)]


def select_timing_set(stats: pd.DataFrame, exclusions: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """The timing slides of each stratum, with the column `sweep_subset`."""
    slides = usable_slides(stats, exclusions)[["cohort", "slide_id", "tissue_mm2"]]
    tcga = slides[slides["cohort"] == TCGA]
    strata = [(TCGA, q, rows, settings["tcga_per_quartile"], settings["sweep_tcga_per_quartile"])
              for q, rows in tcga.assign(stratum=tissue_quartiles(tcga["tissue_mm2"])).groupby("stratum")]
    camelyon = slides[slides["cohort"].isin(CAMELYON)].assign(stratum="camelyon")
    strata.append(("camelyon", None, camelyon, settings["camelyon"], settings["sweep_camelyon"]))
    parts = []
    for cohort, q, rows, k, k_sweep in strata:
        chosen = draw(rows, k, "timing_set", cohort, q)
        sweep = draw(chosen, k_sweep, "sweep_subset", cohort, q)
        parts.append(chosen.assign(sweep_subset=chosen.index.isin(sweep.index)))
    return pd.concat(parts, ignore_index=True)[COLUMNS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", help="tile statistics (default: <qc>/tile_stats.tsv)")
    parser.add_argument("--exclusions", help="slide exclusions, CSV (default: <qc>/excluded_slides.csv)")
    parser.add_argument("--out", help="output table (default: <timing>/timing_set.tsv)")
    args = parser.parse_args(argv)
    cfg = load_config()
    stats_path = Path(args.stats) if args.stats else cfg.output("qc") / "tile_stats.tsv"
    exclusions_path = Path(args.exclusions) if args.exclusions else cfg.output("qc") / "excluded_slides.csv"
    out = check_output(cfg, args.out or cfg.output("timing") / "timing_set.tsv")
    stats = pd.read_csv(stats_path, sep="\t", dtype={"slide_id": str})
    exclusions = pd.read_csv(exclusions_path, dtype={"slide_id": str})
    settings = cfg["timing"]["set"]
    table = select_timing_set(stats, exclusions, settings)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False, float_format="%.6g")
    usable = usable_slides(stats, exclusions)
    write_provenance(out, inputs=[stats_path, exclusions_path], config_path=cfg.path,
                     extra={"step": "timing_set", "settings": settings,
                            "usable_slides": usable["cohort"].value_counts().to_dict()})
    print(table.groupby("stratum", sort=False)["sweep_subset"].agg(slides="count", sweep="sum").to_string())
    print(f"{len(table)} timing slides, {int(table['sweep_subset'].sum())} in the sweep subset: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
