"""The tile statistics of each slide.

Run from the root of the repository, after `source configs/env.sh`, when
run_trident.py has made the grids and the mask before the GrandQC pass
(`--before-artifacts`):

    uv run python -m aim1.tiling.tile_stats                   # the pilot set
    uv run python -m aim1.tiling.tile_stats --slides <table>  # any slide table

For each slide the table gives:

- the tissue area of the final Trident mask and of the HEST mask before the
  GrandQC pass; the masked area and fraction (HEST tissue that is not in the final mask)
  and the added fraction (final mask outside the HEST mask), both relative to the
  HEST area;
- on each grid, the number of tiles N and the tile side in level-0 pixels and in µm
  (Trident sets the magnification from pixel-size bands, so the side depends on
  the scanner);
- the ratio of N between grid pairs (`tile_stats.ratio_pairs`), its expected
  value from the tile sides, and a flag when it is more than `ratio_tolerance`
  from that value.

Output: `paths.outputs.qc`/pilot_tile_stats.tsv (or `<table stem>_tile_stats.tsv`),
with provenance. `--trident-root`, `--before-root` and `--out` make the same table
for other Trident outputs, for example those made with `--remove_artifacts`.
--slides accepts multiple manifests with an explicit --out. Add --annotation-slides
for the annotation_only job. Existing outputs are kept.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from shapely.errors import GEOSException

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output, read_slides
from aim1.tiling.qc_overlay import read_tissue
from aim1.tiling.run_trident import coords_dir_name, given_mpp


def mask_areas(final, hest, mpp: float) -> dict:
    """Areas in mm², and the masked and added parts as fractions of the HEST area."""
    mm2 = mpp ** 2 / 1e6
    kept = 0.0 if final.is_empty else final.intersection(hest).area
    added = 0.0 if final.is_empty else final.difference(hest).area
    masked = max(0.0, hest.area - kept)
    return {"tissue_mm2": (0.0 if final.is_empty else final.area) * mm2,
            "hest_tissue_mm2": hest.area * mm2,
            "masked_mm2": masked * mm2,
            "masked_fraction": masked / hest.area if hest.area else float("nan"),
            "added_fraction": added / hest.area if hest.area else float("nan")}


def expected_ratio(fine: dict, coarse: dict) -> float:
    """N(fine)/N(coarse) for equal tissue: the ratio of the tile areas in level-0 pixels."""
    side = lambda g: g["patch_size"] / g["mag"]
    return (side(coarse) / side(fine)) ** 2


def ratio_checks(n: dict, grids: dict, pairs: list, tolerance: float) -> dict:
    out = {}
    for a, b in pairs:
        ratio = n[a] / n[b] if n.get(b) else float("nan")
        expected = expected_ratio(grids[a], grids[b])
        out[f"N_{a}/N_{b}"] = ratio
        out[f"expected_{a}/{b}"] = expected
        out[f"flag_{a}/{b}"] = bool(abs(ratio / expected - 1) > tolerance) if np.isfinite(ratio) else False
    return out


def grid_tiles(h5: Path) -> tuple[int, float]:
    with h5py.File(h5) as f:
        return f["coords"].shape[0], float(f["coords"].attrs["patch_size_level0"])


def slide_stats(r, cfg, grid_dirs: dict) -> tuple[dict, list[Path]]:
    """Measure one slide; unavailable files stay missing, rather than becoming N=0."""
    mpp = r.mpp_x if not pd.isna(r.mpp_x) else given_mpp(cfg["pixel_size_overrides"], r.cohort, r.slide_id, None)
    row = {"cohort": r.cohort, "slide_id": r.slide_id, "mpp": mpp}
    notes, inputs, n = [], [], {}
    stem = Path(r.path).stem
    if mpp is None or not np.isfinite(mpp) or mpp <= 0:
        notes.append("no valid pixel size")
        mpp = float("nan")
    final_path = Path(r.job_dir) / "contours_geojson" / f"{stem}.geojson"
    hest_path = Path(r.before_job_dir) / "contours_geojson" / f"{stem}.geojson"
    inputs.extend(p for p in (final_path, hest_path) if p.is_file())
    try:
        if (Path(r.job_dir) / "contours" / f"{stem}.jpg.lock").exists():
            raise ValueError("segmentation is still locked")
        if (Path(r.before_job_dir) / "contours" / f"{stem}.jpg.lock").exists():
            raise ValueError("HEST segmentation is still locked")
        final, hest = read_tissue(final_path), read_tissue(hest_path)
        row.update(mask_areas(final, hest, mpp))
        if final.is_empty:
            notes.append("empty final tissue mask")
        if hest.is_empty:
            notes.append("empty HEST mask")
    except (OSError, ValueError, KeyError, GEOSException) as error:
        notes.append(f"mask measurement failed: {error}")
    for g, d in grid_dirs.items():
        if r.cohort == "tiger" and not r.slide_id.upper().startswith("TCGA-") and g != "G256l":
            continue
        h5 = Path(r.job_dir) / d / "patches" / f"{stem}_patches.h5"
        if h5.is_file():
            inputs.append(h5)
        try:
            if h5.with_name(h5.name + ".lock").exists():
                raise ValueError("coordinates are still locked")
            n[g], side = grid_tiles(h5)
            row.update({f"N_{g}": n[g], f"side_px_{g}": side, f"side_um_{g}": side * mpp})
        except (OSError, ValueError, KeyError) as error:
            notes.append(f"{g} measurement failed: {error}")
    settings = cfg["tile_stats"]
    pairs = [p for p in settings["ratio_pairs"] if all(g in n for g in p)]
    row.update(ratio_checks(n, cfg["trident"]["grids"], pairs, settings["ratio_tolerance"]))
    row["note"] = "; ".join(notes)
    return row, inputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", nargs="+", help="one or more slide tables (default: the pilot set)")
    parser.add_argument("--annotation-slides", help="slide table in the exact annotation_only job directory")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    parser.add_argument("--before-root", help="masks before the GrandQC pass (default: <qc>/trident_before_artifacts)")
    parser.add_argument("--out", help="output table (default: in paths.outputs.qc)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    slides, inputs = read_slides(cfg, args.slides, args.annotation_slides)
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    before_root = Path(args.before_root) if args.before_root else cfg.output("qc") / "trident_before_artifacts"
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    if args.trident_root or args.before_root:
        normal = slides["job_dir"].map(lambda p: Path(p).is_relative_to(cfg.output("trident")))
        for i in slides.index[normal]:
            relative = Path(slides.at[i, "job_dir"]).relative_to(cfg.output("trident"))
            slides.at[i, "job_dir"] = str(root / relative)
            slides.at[i, "before_job_dir"] = str(before_root / relative)
    name = "pilot_tile_stats.tsv" if not args.slides else f"{Path(args.slides[0]).stem}_tile_stats.tsv"
    if args.slides and len(args.slides) > 1 and not args.out:
        parser.error("Give --out for multiple slide tables")
    out = check_output(cfg, args.out or cfg.output("qc") / name)
    rows = []
    for r in slides.itertuples():
        row, used = slide_stats(r, cfg, grid_dirs)
        inputs.extend(used)
        rows.append(row)
        print(f"{r.cohort} {r.slide_id}: {row['note'] or 'measured'}", flush=True)

    table = pd.DataFrame(rows)
    for col in ("tissue_mm2", "hest_tissue_mm2", "masked_mm2", "masked_fraction", "added_fraction", *[f"N_{g}" for g in grid_dirs]):
        if col not in table:
            table[col] = float("nan")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        table.to_csv(f, sep="\t", index=False, float_format="%.6g")
    write_provenance(out, inputs=inputs, config_path=cfg.path,
                     extra={"trident_root": str(root), "before_root": str(before_root)})
    summary = table.groupby("cohort")["masked_fraction"].agg(["count", "median", "max"])
    print(summary.round(3).to_string())
    flags = [c for c in table.columns if c.startswith("flag_")]
    for c in flags:
        print(f"{c}: {int(table[c].sum())} of {len(table)} slides more than "
              f"{cfg['tile_stats']['ratio_tolerance']:.0%} from the expected ratio")
    print(f"Table: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
