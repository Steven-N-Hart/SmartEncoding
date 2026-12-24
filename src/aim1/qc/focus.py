"""The whole-slide focus check.

Run from the root of the repository, after `source configs/env.sh`, when Trident
has segmented the slides (run_trident.py):

    uv run python -m aim1.qc.focus                    # the pilot set
    uv run python -m aim1.qc.focus --slides <table>   # any slide table

Trident removes only pen marks, so a slide that is out of focus as a
whole keeps its tissue mask. For each slide, the script draws seeded points inside
the Trident tissue mask, reads a crop around each point at full resolution, and
shrinks it by block averaging to about `target_mpp` µm per pixel. It keeps
`crops` crops that are mostly tissue, so glass does not count, and computes the
variance of the Laplacian of each grey crop. The focus score is a high percentile
(`score_percentile`) of these values: fat has little texture even when it is in
focus, so a median would be low on a fatty but sharp slide, but a slide that is
out of focus as a whole is soft even in its most cellular crops. A slide whose
score is below `threshold` is out of focus, and `aim1.qc.exclusions` excludes it.

The crops come from full resolution, not from the pyramid levels, so the score
does not depend on how soft a scanner's downsampled levels are.

Output: `paths.outputs.qc`/focus.tsv (or `<table stem>_focus.tsv`), with
provenance. Constants: `focus_check` in configs/aim1.yaml.
--slides accepts multiple manifests with an explicit --out. Add
--annotation-slides for the annotation_only job. Sampling uses aim1.seeds.
Existing outputs are kept; use a new output name or version directory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openslide import OpenSlideError
from scipy.ndimage import laplace
from shapely import contains_xy
from shapely.errors import GEOSException

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output, read_slides
from aim1.qc.readers import open_slide
from aim1.seeds import rng as seeded_rng
from aim1.tiling.qc_overlay import read_tissue
from aim1.tiling.run_trident import given_mpp

GREY = np.array([0.299, 0.587, 0.114])


def laplacian_variance(grey: np.ndarray) -> float:
    return float(laplace(np.asarray(grey, dtype=float)).var())


def focus_score(values: list[float], percentile: float) -> float:
    return float(np.percentile(values, percentile)) if len(values) else float("nan")


def focus_factor(mpp: float, target_mpp: float) -> int:
    """The integer block size that brings a pixel of `mpp` µm nearest to `target_mpp`."""
    return max(1, int(round(target_mpp / mpp)))


def downsample(rgb: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return rgb
    h, w = (rgb.shape[0] // factor) * factor, (rgb.shape[1] // factor) * factor
    return rgb[:h, :w].reshape(h // factor, factor, w // factor, factor, -1).mean(axis=(1, 3))


def is_tissue(rgb: np.ndarray, threshold: float, min_fraction: float) -> bool:
    """Stained pixels have a range of RGB values above `threshold`; glass and fat do not."""
    rgb = np.asarray(rgb, dtype=int)
    return bool(((rgb.max(axis=2) - rgb.min(axis=2)) > threshold).mean() >= min_fraction)


def points_inside(region, n: int, rng: np.random.Generator, batch: int = 4096, max_batches: int = 1000) -> np.ndarray:
    """`n` random points inside `region`, uniform over its area."""
    x0, y0, x1, y1 = region.bounds
    found = []
    for _ in range(max_batches):
        xy = rng.uniform((x0, y0), (x1, y1), size=(batch, 2))
        found.append(xy[contains_xy(region, xy[:, 0], xy[:, 1])])
        if sum(len(f) for f in found) >= n:
            break
    return np.concatenate(found)[:n]


def slide_focus(path: Path, region, mpp: float, rng: np.random.Generator, p: dict) -> dict:
    reader = open_slide(path)
    w, h = reader.dimensions
    factor = focus_factor(mpp, p["target_mpp"])
    side = p["crop_px"] * factor
    scores = []
    for x, y in points_inside(region, p["crops"] * p["max_draws_per_crop"], rng):
        if len(scores) >= p["crops"]:
            break
        x, y = int(x) - side // 2, int(y) - side // 2
        if x < 0 or y < 0 or x + side > w or y + side > h:
            continue
        rgb = downsample(reader.crop(x, y, side), factor)
        if is_tissue(rgb, p["tissue_threshold"], p["min_tissue_fraction"]):
            scores.append(laplacian_variance(rgb @ GREY))
    return {"mpp": mpp, "factor": factor, "crops": len(scores),
            "focus_score": focus_score(scores, p["score_percentile"])}


def _rng(seed: int, slide_id: str, cohort: str) -> np.random.Generator:
    return seeded_rng("focus", cohort=cohort, bag=slide_id, seed_index=seed)


def measure_focus(r, cfg) -> tuple[dict, list[Path]]:
    """Keep one row even when a mask or slide cannot be read."""
    p = cfg["focus_check"]
    row = {"cohort": r.cohort, "slide_id": r.slide_id, "focus_score": float("nan"), "crops": 0, "note": ""}
    mask = Path(r.job_dir) / "contours_geojson" / f"{Path(r.path).stem}.geojson"
    inputs = [mask] if mask.is_file() else []
    try:
        if (Path(r.job_dir) / "contours" / f"{Path(r.path).stem}.jpg.lock").exists():
            raise ValueError("segmentation is still locked")
        if not mask.is_file():
            raise ValueError("no Trident tissue mask")
        region = read_tissue(mask)
        if region.is_empty:
            raise ValueError("empty tissue mask")
        mpp = r.mpp_x if not pd.isna(r.mpp_x) else given_mpp(cfg["pixel_size_overrides"], r.cohort, r.slide_id, None)
        if mpp is None or not np.isfinite(mpp) or mpp <= 0:
            raise ValueError("no valid pixel size")
        row.update(slide_focus(Path(r.path), region, mpp, _rng(p["seed"], r.slide_id, r.cohort), p))
        if row["crops"] < p["crops"]:
            row["note"] = f"only {row['crops']} tissue crops"
    except (OSError, ValueError, KeyError, GEOSException, OpenSlideError) as error:
        row["note"] = str(error)
    return row, inputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", nargs="+", help="one or more slide tables (default: the pilot set)")
    parser.add_argument("--annotation-slides", help="slide table of the annotation_only job, in the exact annotation_only job directory")
    parser.add_argument("--out", help="new output table below $D")
    args = parser.parse_args(argv)
    cfg = load_config()
    p = cfg["focus_check"]
    slides, inputs = read_slides(cfg, args.slides, args.annotation_slides)
    name = "focus.tsv" if not args.slides else f"{Path(args.slides[0]).stem}_focus.tsv"
    if args.slides and len(args.slides) > 1 and not args.out:
        parser.error("Give --out for multiple slide tables")
    out = check_output(cfg, args.out or cfg.output("qc") / name)
    rows = []
    for r in slides.itertuples():
        row, used = measure_focus(r, cfg)
        inputs.extend(used)
        rows.append(row)
        print(f"{r.cohort} {r.slide_id}: {row['focus_score']:.1f} ({row['crops']} crops) {row['note']}", flush=True)

    table = pd.DataFrame(rows)
    table["out_of_focus"] = pd.array([pd.NA] * len(table), dtype="boolean")
    measured = table["focus_score"].notna()
    table.loc[measured, "out_of_focus"] = table.loc[measured, "focus_score"] < p["threshold"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        table.to_csv(f, sep="\t", index=False, float_format="%.4g")
    write_provenance(out, inputs=inputs, config_path=cfg.path,
                     extra={"seed_rule": "aim1.seeds: focus|cohort|slide_id, seed_index=focus_check.seed"})
    print(f"{int(table['out_of_focus'].sum())} of {len(table)} slides below {p['threshold']}. Table: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
