"""Stitching seams in the BCNB JPEG files (Supplementary Methods).

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.qc.seams --slides $W/manifests/v1/bcnb.tsv

A scanner images a slide in camera fields and joins them. On some BCNB slides the
fields are joined with a small shift, so the tissue jumps at each field edge. The
script reads the whole grey image at full resolution. For each boundary between two
neighbouring columns, it takes the mean absolute grey step over the pixel pairs that
are both tissue: darker than the glass, and not the black padding of a slide that is
made of several scanned regions. The JPEG blocks of 8 pixels also make steps, so each
boundary is divided by the median of the boundaries at the same place in their blocks,
`neighbours` blocks on each side. This step ratio is about 1, except at a seam. The
script then fits the field grid: the period (in `period_x`) and the phase with the
highest median step ratio on its lines. A median, so that one strong edge does not
make a grid. The control is the median step ratio on the lines halfway between them,
and the seam contrast is the first divided by the second. Rows are measured in the
same way, with `period_y`. A slide whose contrast is at or above `threshold` on either
axis has seams. The table also gives the distance of each grid from the image corner:
the fields of a scan start there, so a grid at the corner confirms the seams.

Output: `paths.outputs.qc`/<table stem>_seams.tsv, with provenance.
Constants: `scan_seams` in configs/aim1.yaml. Only plain image files (BCNB) can be
read whole; other slides get a note. Existing outputs are kept.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output, read_slides
from aim1.qc.readers import IMAGE_EXTENSIONS, ImageReader


def read_grey(path: Path) -> np.ndarray:
    return np.asarray(ImageReader(path).img.convert("L"))


def background_grey(grey: np.ndarray, black_below: int) -> int:
    """The median grey of the slide without its black padding. A biopsy slide is mostly glass."""
    g = grey[::16, ::16]
    g = g[g >= black_below]
    return int(np.median(g)) if g.size else 0


def step_profile(grey: np.ndarray, tissue_below: int, black_below: int = 0,
                 chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For each boundary between neighbouring columns, the mean absolute grey step over
    the pixel pairs that are both tissue (grey from `black_below` to below `tissue_below`),
    and the number of these pairs. Use `grey.T` for the rows."""
    sums = np.zeros(grey.shape[1] - 1)
    pairs = np.zeros(grey.shape[1] - 1, dtype=np.int64)
    for r in range(0, grey.shape[0], chunk):
        g = grey[r:r + chunk].astype(np.int16)
        tissue = (g >= black_below) & (g < tissue_below)
        both = tissue[:, 1:] & tissue[:, :-1]
        sums += (np.abs(np.diff(g, axis=1)) * both).sum(axis=0)
        pairs += both.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / pairs, pairs


def step_ratio(profile: np.ndarray, block: int, neighbours: int) -> np.ndarray:
    """Each boundary divided by the median of the boundaries at the same place in
    their JPEG blocks, `neighbours` blocks on each side."""
    n, pad = len(profile), block * neighbours
    padded = np.r_[np.full(pad, np.nan), profile, np.full(pad, np.nan)]
    shifts = [k * block for k in range(-neighbours, neighbours + 1) if k]
    around = np.stack([padded[pad + s:pad + s + n] for s in shifts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.nanmedian(around, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ref > 0, profile / ref, np.nan)


def _near_max(ratio: np.ndarray, tolerance: int) -> np.ndarray:
    """The highest ratio within `tolerance` boundaries, so a seam can be off the line."""
    padded = np.r_[np.full(tolerance, np.nan), ratio, np.full(tolerance, np.nan)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(np.stack([padded[k:k + len(ratio)] for k in range(2 * tolerance + 1)]), axis=0)


def _on_lines(near: np.ndarray, period: float, phases: np.ndarray, min_lines: int) -> tuple[np.ndarray, np.ndarray]:
    """The median and the mean step ratio on the lines of each phase (NaN with too few lines)."""
    k = np.arange(int(len(near) / period) + 1)
    lines = np.round(phases[:, None] + k[None, :] * period).astype(np.int64)
    inside = lines < len(near)
    values = np.where(inside, near[np.minimum(lines, len(near) - 1)], np.nan)
    enough = (~np.isnan(values)).sum(axis=1) >= min_lines
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        medians, means = np.nanmedian(values, axis=1), np.nanmean(values, axis=1)
    return np.where(enough, medians, np.nan), np.where(enough, means, np.nan)


def fit_grid(ratio: np.ndarray, periods: np.ndarray, tolerance: int, min_lines: int) -> dict:
    """The field grid with the highest median step ratio on its lines (the mean breaks
    ties, so the period is not loose), the median step ratio halfway between its lines,
    and the distance (px) of the grid from the image corner. A line at boundary i is a
    seam at pixel i + 1."""
    near = _near_max(ratio, tolerance)
    best = {"period": np.nan, "phase": np.nan, "corner": np.nan, "on_lines": np.nan,
            "between_lines": np.nan, "contrast": np.nan}
    top = (-np.inf, -np.inf)
    for period in periods:
        phases = np.arange(int(period), dtype=float)
        medians, means = _on_lines(near, period, phases, min_lines)
        valid = np.flatnonzero(~np.isnan(medians))
        if not len(valid):
            continue
        i = valid[np.lexsort((means[valid], medians[valid]))[-1]]
        if (medians[i], means[i]) > top:
            top = (medians[i], means[i])
            best.update(period=float(period), phase=int(phases[i]) + 1, on_lines=float(medians[i]))
    if not np.isnan(best["on_lines"]):
        phase, period = best["phase"], best["period"]
        between = _on_lines(near, period, np.array([phase - 1 + period / 2]), min_lines)[0][0]
        best.update(corner=float(min(phase, period - phase)), between_lines=float(between),
                    contrast=float(best["on_lines"] / between))
    return best


def slide_seams(path: Path, p: dict) -> dict:
    grey = read_grey(path)
    background = background_grey(grey, p["black_below"])
    row = {"width": grey.shape[1], "height": grey.shape[0], "background": background}
    for axis, image, key in (("x", grey, "period_x"), ("y", grey.T, "period_y")):
        profile, pairs = step_profile(image, background - p["tissue_below_background"], p["black_below"])
        profile[pairs < p["min_tissue_pairs"]] = np.nan
        ratio = step_ratio(profile, p["jpeg_block"], p["neighbours"])
        lo, hi = p[key]
        fit = fit_grid(ratio, np.arange(lo, hi + p["period_step"] / 2, p["period_step"]),
                       p["tolerance_px"], p["min_lines"])
        row.update({f"{k}_{axis}": v for k, v in fit.items()})
    contrasts = [row["contrast_x"], row["contrast_y"]]
    row["seams"] = bool(np.nanmax(contrasts) >= p["threshold"]) if not np.isnan(contrasts).all() else None
    return row


def measure(args) -> dict:
    r, p = args
    row = {"cohort": r["cohort"], "slide_id": r["slide_id"], "note": ""}
    try:
        if Path(r["path"]).suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("not a plain image file")
        row.update(slide_seams(Path(r["path"]), p))
        if row.get("seams") is None:
            row["note"] = f"fewer than {p['min_lines']} field lines with tissue"
    except (OSError, ValueError) as error:
        row["note"] = str(error)
    return row


COLUMNS = ["cohort", "slide_id", "width", "height", "background",
           *(f"{k}_{a}" for a in "xy" for k in ("period", "phase", "corner", "on_lines", "between_lines", "contrast")),
           "seams", "note"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", required=True, help="slide table, e.g. the BCNB manifest")
    parser.add_argument("--workers", type=int, default=8, help="slides read at the same time (about 3 GB each)")
    parser.add_argument("--out", help="new output table below $D")
    args = parser.parse_args(argv)
    cfg = load_config()
    p = cfg["scan_seams"]
    slides, inputs = read_slides(cfg, [args.slides])
    out = check_output(cfg, args.out or cfg.output("qc") / f"{Path(args.slides).stem}_seams.tsv")
    rows = []
    with Pool(args.workers) as pool:
        for row in pool.imap(measure, [(r, p) for r in slides.to_dict("records")]):
            rows.append(row)
            print(f"{row['cohort']} {row['slide_id']}: x {row.get('contrast_x', np.nan):.2f} "
                  f"y {row.get('contrast_y', np.nan):.2f} {row['note']}", flush=True)
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table["seams"] = table["seams"].astype("boolean")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        table.to_csv(f, sep="\t", index=False, float_format="%.4g")
    write_provenance(out, inputs=inputs, config_path=cfg.path,
                     extra={"slides": "the image files named in the slide table"})
    measured = table["seams"].notna()
    print(f"{int(table['seams'].sum())} of {int(measured.sum())} measured slides have seams "
          f"(contrast >= {p['threshold']}); {int((~measured).sum())} not measured. Table: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
