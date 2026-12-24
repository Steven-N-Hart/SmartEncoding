"""The lesion hit of each arm, from the bag index store (main text, section on lesion size).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.analysis.lesion_hits --out $W/analysis/v1/lesion_hits

For each positive CAMELYON slide with exhaustive contours (`camelyon_lesions_v2.tsv`), grid, arm and
budget of the bag index store (`aim1.select.make_bags`), a draw hits when one or more of its selected
tiles has its center in a lesion (the lesion tile labels). The store holds the selections of
every draw, so the hit needs no model. A slide with no lesion tile on a grid stays in the table: it has
a floor of 0 and cannot be hit. The floor of a slide is the exact hypergeometric hit probability of b
uniform random tiles (`aim1.floor.p_hit_count`) from its N, L and b. The run stops if a draw does not
have b tiles (`aim1.select.budgets`) or if L differs from the lesion tile labels.

The hit and the floor of the table cover all positive slides with exhaustive contours. Detection
retention needs A0 and keeps only the slides that A0 detects, so it uses a subset of these slides:
`slide_hits.tsv` has one row for each slide.

Outputs, in a new directory:

- slide_hits.tsv: cohort, slide, size stratum, grid, arm, budget, N, L, b, draws, hits, hit rate, floor.
- by_stratum.tsv: for each grid, arm, budget and size stratum, the slides, the median L, the mean floor,
  the mean hit rate and the Wilson interval of the pooled draws (`analysis.ci_level`).
- by_L.tsv: the same by bins of L (`analysis.lesion_hits.l_edges`), for Fig. 4a.
- table7_cells.tex: the cells of Supplementary Table 7 (A1, `table_fraction`, `grid`) for the strata.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest

from aim1.annotations.camelyon import LESION_TABLE
from aim1.config import load_config
from aim1.floor import p_hit_count
from aim1.provenance import write_provenance
from aim1 import seeds
from aim1.qc.inputs import check_output
from aim1.select.budgets import bag_budgets

SHIFT = 1 << 32   # a tile is slide code * SHIFT + row, so one integer holds both


def slide_hits(selected: pd.DataFrame, lesion_tiles: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """One row for each slide of `info` (index slide; columns N, L, b): its draws, hits, hit rate and floor.
    `selected` has the bag-store columns bag, draw, slide and row; `lesion_tiles` has slide and row."""
    if (selected["bag"] != selected["slide"]).any():
        raise ValueError("A CAMELYON bag must be one slide: a bag has the tiles of another slide")
    if not set(selected["slide"]) <= set(info.index):
        raise ValueError(f"Slides without N, L and b: {sorted(set(selected['slide']) - set(info.index))[:5]}")
    n_tiles = selected.groupby(["slide", "draw"]).size()
    wrong = n_tiles[n_tiles.to_numpy() != info["b"].reindex(n_tiles.index.get_level_values("slide")).to_numpy()]
    if len(wrong):
        (slide, draw), n = next(iter(wrong.items()))
        raise ValueError(f"{len(wrong)} draws do not have b tiles; slide {slide} draw {draw} has {n} tiles, "
                         f"the budget is {int(info.loc[slide, 'b'])} tiles")
    code = {s: i for i, s in enumerate(info.index)}
    tile = lambda f: f["slide"].map(code).to_numpy(np.int64) * SHIFT + f["row"].to_numpy(np.int64)
    known = lesion_tiles[lesion_tiles["slide"].isin(code)]
    in_lesion = np.isin(tile(selected), tile(known))
    draw_hit = pd.Series(in_lesion).groupby([selected["slide"].to_numpy(), selected["draw"].to_numpy()]).any()
    per_slide = draw_hit.groupby(level=0).agg(draws="size", hits="sum").reindex(info.index)
    if per_slide["draws"].isna().any():
        raise ValueError(f"Slides without draws: {per_slide.index[per_slide['draws'].isna()][:5].tolist()}")
    out = info[["N", "L", "b"]].astype(int).join(per_slide.astype(int)).reset_index()
    out["hit_rate"] = out["hits"] / out["draws"]
    out["floor"] = p_hit_count(out["N"].to_numpy(), out["L"].to_numpy(), out["b"].to_numpy())
    return out[["slide", "N", "L", "b", "draws", "hits", "hit_rate", "floor"]]


def hit_tables(bag_roots: dict[str, Path], lesions: pd.DataFrame, labels: pd.DataFrame, grids, arms,
               budgets: dict) -> pd.DataFrame:
    """The slide hits of every cohort, grid, arm and budget. `lesions` has the columns of
    `camelyon_lesions_v2.tsv` and `labels` those of `camelyon_tile_labels.parquet`."""
    tables = []
    for cohort, root in bag_roots.items():
        slides = lesions[lesions["cohort"] == cohort].set_index("slide")
        for grid in grids:
            tiles = labels[(labels["cohort"] == cohort) & (labels["grid"] == grid) & (labels["label"] == "tumor")]
            counts = tiles.groupby("slide").size().reindex(slides.index, fill_value=0)
            if (counts != slides[f"L_{grid}"]).any():
                bad = counts.index[counts != slides[f"L_{grid}"]]
                raise ValueError(f"{cohort} {grid}: the lesion tiles of {len(bad)} slides differ from the labels, "
                                 f"for example {bad[0]}")
            lesion_tiles = tiles.rename(columns={"tile_index": "row"})[["slide", "row"]]
            b = {s: dict(bag_budgets(int(n), budgets)) for s, n in slides[f"N_{grid}"].items()}
            for arm in arms:
                for name in next(iter(b.values())):
                    info = pd.DataFrame({"N": slides[f"N_{grid}"], "L": slides[f"L_{grid}"],
                                         "b": [b[s][name] for s in slides.index]})
                    chosen = pq.read_table(root / grid / arm / f"{name}.parquet",
                                           filters=[("slide", "in", list(slides.index))]).to_pandas()
                    t = slide_hits(chosen, lesion_tiles, info)
                    tables.append(t.assign(cohort=cohort, size_stratum=slides.loc[t["slide"], "size_stratum"].to_numpy(),
                                           grid=grid, arm=arm, budget=name))
    cols = ["cohort", "slide", "size_stratum", "grid", "arm", "budget", "N", "L", "b", "draws", "hits", "hit_rate",
            "floor"]
    return pd.concat(tables, ignore_index=True)[cols]


def summarize(table: pd.DataFrame, by: list[str], ci_level: float = 0.95) -> pd.DataFrame:
    """Slides, median L, mean floor and mean hit rate of each group of `by`, with the Wilson interval of the
    hits pooled over the draws of its slides."""
    rows = []
    for key, g in table.groupby(by, sort=False):
        k, n = int(g["hits"].sum()), int(g["draws"].sum())
        low, high = binomtest(k, n).proportion_ci(confidence_level=ci_level, method="wilson")
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "slides": len(g),
                     "median_L": float(g["L"].median()), "floor": float(g["floor"].mean()),
                     "hit": float(g["hit_rate"].mean()), "hit_low": low, "hit_high": high})
    return pd.DataFrame(rows)


def l_bin(L: pd.Series, edges) -> pd.Series:
    """The lower edge of the right-open bin of each L. The first edge is 0, so slides with no lesion tile have a bin."""
    edges = np.asarray(edges)
    return pd.Series(edges[np.searchsorted(edges, L.to_numpy(), side="right") - 1], index=L.index)


def strata_order(lesions: pd.DataFrame) -> list[str]:
    """The size strata from the largest lesions to the smallest, as in Supplementary Table 7."""
    return lesions.groupby("size_stratum")["d_mm"].max().sort_values(ascending=False).index.tolist()


def latex_cells(summary: pd.DataFrame, strata: list[str]) -> str:
    """The cells of Supplementary Table 7 for each stratum; the four retention columns hold a placeholder dash."""
    s = summary.set_index("size_stratum")
    return "\n".join(f"{int(s.loc[k, 'slides'])} & {s.loc[k, 'median_L']:g} & {s.loc[k, 'floor']:.2f} & "
                     f"{s.loc[k, 'hit']:.2f} & " + " & ".join([r"\tbd"] * 4) + r"\\" for k in strata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="a new directory")
    args = parser.parse_args(argv)
    cfg = load_config()
    c, ci = cfg["analysis"]["lesion_hits"], float(cfg["analysis"]["ci_level"])
    out = check_output(cfg, args.out)
    lesions_path = cfg.output("annotations") / LESION_TABLE
    labels_path = cfg.output("annotations") / "camelyon_tile_labels.parquet"
    lesions = pd.read_csv(lesions_path, sep="\t")
    lesions = lesions[lesions["exhaustive"] & lesions["cohort"].isin(c["cohorts"])]
    roots = {co: cfg.output("bags") / co for co in c["cohorts"]}
    grids = list(cfg["trident"]["grids"])
    table = hit_tables(roots, lesions, pd.read_parquet(labels_path), grids, c["arms"], cfg["budgets"])
    table["l_bin"] = l_bin(table["L"], c["l_edges"])
    keys = ["grid", "arm", "budget"]
    by_stratum, by_L = summarize(table, keys + ["size_stratum"], ci), summarize(table, keys + ["l_bin"], ci)
    chosen = by_stratum[(by_stratum["grid"] == c["grid"]) & (by_stratum["arm"] == "A1")
                        & (by_stratum["budget"] == seeds.budget(fraction=c["table_fraction"]))]
    out.mkdir(parents=True)
    inputs = [lesions_path, labels_path, *(r.with_suffix(".provenance.json") for r in roots.values())]
    for name, frame in {"slide_hits.tsv": table.drop(columns="l_bin"), "by_stratum.tsv": by_stratum,
                        "by_L.tsv": by_L}.items():
        frame.to_csv(out / name, sep="\t", index=False, float_format="%.6g")
        write_provenance(out / name, inputs=inputs, config_path=cfg.path,
                         extra={"step": "lesion_hits", "lesion_hits": dict(c), "slides": int(lesions.shape[0])})
    (out / "table7_cells.tex").write_text(latex_cells(chosen, strata_order(lesions)) + "\n")
    write_provenance(out / "table7_cells.tex", inputs=[out / "by_stratum.tsv"], config_path=cfg.path,
                     extra={"step": "lesion_hits", "grid": c["grid"], "fraction": c["table_fraction"]})
    print(chosen.round(3).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
