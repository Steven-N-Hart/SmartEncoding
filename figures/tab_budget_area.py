"""Supplementary Table 2: the tissue area that a count budget covers.

A count budget of b tiles covers at most b times the area of one tile. The tile side is the patch size times the
pixel size of the magnification (0.5 um per pixel at 20x and 1.0 um per pixel at 10x), on the grid of each encoder
(`trident.grids`). A slide with fewer than b tiles is encoded whole, so its area is smaller. It calculates
nothing else. It writes one row for each count of `budgets.counts`, in the column order of the table, to
`generated/tab_budget_area.tex`. The rows follow the Tile row of Supplementary Table 2.

Run from the root of the clone, after `source configs/env.sh`:
    uv run python figures/tab_budget_area.py
(`--out` gives another file, for a test.)
"""
import argparse
from pathlib import Path

from aim1.config import load_config
from aim1.provenance import write_provenance

OUT = Path(__file__).resolve().parents[1] / "generated" / "tab_budget_area.tex"
ENCODERS = ["uni_v2", "virchow2", "conch_v15", "ctranspath", "gigapath", "gigapath-flash"]   # the columns of the table


def tile_side_um(grid: dict) -> float:
    """The side of a tile: patch size times the pixel size at the magnification (10 / mag um per pixel)."""
    return grid["patch_size"] * 10 / grid["mag"]


def encoder_sides(grids: dict, encoders=ENCODERS) -> dict[str, float]:
    """The tile side in um of each encoder, from the grid that lists it."""
    sides = {e: tile_side_um(g) for g in grids.values() for e in g["encoders"]}
    missing = [e for e in encoders if e not in sides]
    if missing:
        raise ValueError(f"No grid for {missing}")
    return {e: sides[e] for e in encoders}


def area_mm2(count: int, side_um: float) -> float:
    return count * (side_um / 1000) ** 2


def entry(area: float) -> str:
    return f"{area:.2f}" if area < 10 else f"{area:.1f}"


def table_rows(grids: dict, counts, encoders=ENCODERS) -> list[str]:
    sides = encoder_sides(grids, encoders)
    rows = [rf"\multicolumn{{{1 + len(encoders)}}}{{@{{}}l}}{{Tissue covered by a count budget of $b$ tiles (mm$^2$)}}\\"]
    for c in counts:
        rows.append(" & ".join([f"{c:,} tiles"] + [entry(area_mm2(c, sides[e])) for e in encoders]) + r"\\")
    return rows


def main(argv=None):
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    lines = table_rows(cfg["trident"]["grids"], cfg["budgets"]["counts"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Written by figures/tab_budget_area.py. Do not edit.\n" + "\n".join(lines) + "\n")
    write_provenance(out, inputs=[], config_path=cfg.path, extra={"step": "budget_area"})
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
