"""Put annotation outlines on a tile grid and check that they align.

Run from the root of the repository, after `source configs/env.sh`, when Trident
has made the grid (run_trident.py):

    uv run python -m aim1.tiling.qc_overlay --cohort tiger
    uv run python -m aim1.tiling.qc_overlay --cohort camelyon16

The outlines (ASAP XML), the Trident tissue contours and the tile coordinates are
all in level-0 pixels of the slide file. For each slide the script writes, below
`paths.outputs.qc`/overlay/<cohort>/:

- `<slide>.png` (each panel with a scale bar): left, the thumbnail with the tissue contour (green), the contour
  before artifact removal (cyan, when run_trident.py --before-artifacts made it),
  the outlines (one colour for each group) and the tiles whose centre is inside an
  outline (yellow); right, a zoom on one outline edge with every tile of the grid.
  The blue box on the thumbnail is the zoom window.
- `alignment.tsv`, with provenance: for each slide and outline group, the fraction of
  the outline area inside the tissue mask, inside the mask before artifact removal
  and on tiles, the number of tiles centred inside, and the tile side in µm.

If the outlines and the tiles were in different frames (a scale or an offset), most
of the outline area would fall outside the tissue and off the tiles. Constants:
`qc_overlay` in configs/aim1.yaml.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from shapely import STRtree, contains_xy, make_valid, union_all
from shapely.geometry import box, shape

from aim1.annotations.asap import read_asap
from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, given_mpp, job_subdirs, plan_jobs

COLOURS = ["#e41a1c", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#377eb8", "#999999", "#4daf4a"]
TISSUE, BEFORE, TILE, CENTRED, WINDOW = "#00c000", "#00d0d0", "#202020", "#ffd700", "#0050ff"
BAR_LENGTHS_UM = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)


def scale_bar_px(um: float, mpp: float, scale: float) -> int:
    """Length in display pixels of `um` µm, for level-0 pixels of `mpp` µm shown at `scale`."""
    return int(round(um / mpp * scale))


def nice_bar_um(panel_px: int, um_per_px: float, fraction: float = 0.2) -> float:
    """The longest round length that is at most `fraction` of the panel width."""
    fits = [b for b in BAR_LENGTHS_UM if b <= fraction * panel_px * um_per_px]
    return fits[-1] if fits else BAR_LENGTHS_UM[0]


def bar_label(um: float) -> str:
    return f"{um / 1000:g} mm" if um >= 1000 else f"{um:g} µm"


def draw_scale_bar(draw, image_size: tuple[int, int], mpp: float, scale: float, um: float | None = None) -> None:
    """A black bar with its length, at the bottom left of an image shown at `scale` of level 0."""
    um = um or nice_bar_um(image_size[0], mpp / scale)
    n, y = scale_bar_px(um, mpp, scale), image_size[1] - 10
    draw.rectangle([8, y - 16, 16 + n + 8 * len(bar_label(um)), y + 6], fill="white")
    draw.line([(10, y), (10 + n, y)], fill="black", width=4)
    draw.text((14 + n, y - 12), bar_label(um), fill="black")


def alignment_stats(outlines: list, coords: np.ndarray, tile_size: float, tissue, before=None) -> dict:
    """Fractions of the outline area inside the tissue mask (and the mask before
    artifact removal) and on the tiles (tiles do not overlap), and the number of
    tiles whose centre is inside the outlines."""
    outline = union_all(outlines)
    area = outline.area
    tiles = [box(x, y, x + tile_size, y + tile_size) for x, y in coords]
    tree = STRtree(tiles)
    on_tiles = sum(tiles[i].intersection(outline).area for i in tree.query(outline, predicate="intersects"))
    centres = coords + tile_size / 2
    stats = {"outline_in_tissue": outline.intersection(tissue).area / area}
    if before is not None:
        stats["outline_in_tissue_before_artifacts"] = outline.intersection(before).area / area
    return stats | {
        "outline_on_tiles": on_tiles / area,
        "tiles_centered_inside": int(contains_xy(outline, centres[:, 0], centres[:, 1]).sum()),
    }


def read_tissue(geojson: Path):
    features = json.loads(Path(geojson).read_text())["features"]
    return make_valid(union_all([shape(f["geometry"]) for f in features]))


def read_tiles(h5: Path) -> tuple[np.ndarray, float]:
    with h5py.File(h5) as f:
        return f["coords"][:], float(f["coords"].attrs["patch_size_level0"])


def xml_path(cfg, row) -> Path:
    if row.cohort == "tiger":
        return Path(cfg["cohorts"]["tiger"][f"{row.subset}_xml_dir"]) / f"{row.slide_id}.xml"
    if row.cohort == "camelyon16":
        return Path(cfg["cohorts"]["camelyon16"]["annotation_dir"]) / f"{row.slide_id}.xml"
    raise ValueError(f"No outline files for cohort {row.cohort}")


def _rings(geom):
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type == "Polygon":
            yield g.exterior
            yield from g.interiors
        elif hasattr(g, "geoms"):
            yield from _rings(g)


def draw_geom(draw, geom, scale, offset, colour, width):
    for ring in _rings(geom):
        xy = (np.asarray(ring.coords) - offset) * scale
        draw.line([tuple(p) for p in xy] + [tuple(xy[0])], fill=colour, width=width)


def _draw_boxes(draw, coords, size, scale, offset, colour, width):
    for x, y in (coords - offset) * scale:
        draw.rectangle([x, y, x + size * scale, y + size * scale], outline=colour, width=width)


def zoom_centre(groups: dict, skip: list[str]) -> np.ndarray:
    """A point on the edge of the largest outline, so the zoom shows outline, tissue and tiles."""
    polygons = [p for g, ps in groups.items() if g not in skip for p in ps] or \
               [p for ps in groups.values() for p in ps]
    parts = [q for p in polygons for q in getattr(p, "geoms", [p]) if q.geom_type == "Polygon"]
    ring = np.asarray(max(parts, key=lambda q: q.area).exterior.coords)
    return ring[np.argmax(ring[:, 0])]


def render(slide_path: Path, groups: dict, colours: dict, tissue, before, coords, tile_size, mpp: float,
           o: dict) -> Image.Image:
    import openslide
    s = openslide.OpenSlide(str(slide_path))
    W, H = s.dimensions
    thumb = s.get_thumbnail((o["thumbnail_px"], o["thumbnail_px"])).convert("RGB")
    t_scale = thumb.width / W
    centres = coords + tile_size / 2
    outline = union_all([p for ps in groups.values() for p in ps])
    inside = contains_xy(outline, centres[:, 0], centres[:, 1])

    half = o["zoom_tiles"] * tile_size / 2
    cx, cy = zoom_centre(groups, o["zoom_skip_groups"])
    x0, y0 = max(0, cx - half), max(0, cy - half)
    win = (min(W, x0 + 2 * half) - x0, min(H, y0 + 2 * half) - y0)
    level = s.get_best_level_for_downsample(win[0] / o["zoom_px"])
    ds = s.level_downsamples[level]
    zoom = s.read_region((int(x0), int(y0)), level, (int(win[0] / ds), int(win[1] / ds))).convert("RGB")
    zoom = zoom.resize((o["zoom_px"], int(o["zoom_px"] * win[1] / win[0])))
    z_scale = zoom.width / win[0]

    d = ImageDraw.Draw(thumb)
    if before is not None:
        draw_geom(d, before, t_scale, 0, BEFORE, 1)
    draw_geom(d, tissue, t_scale, 0, TISSUE, 2)
    _draw_boxes(d, coords[inside], tile_size, t_scale, 0, CENTRED, 1)
    for g, ps in groups.items():
        for p in ps:
            draw_geom(d, p, t_scale, 0, colours[g], 2)
    d.rectangle([x0 * t_scale, y0 * t_scale, (x0 + win[0]) * t_scale, (y0 + win[1]) * t_scale], outline=WINDOW, width=3)
    draw_scale_bar(d, thumb.size, mpp, t_scale)

    d = ImageDraw.Draw(zoom)
    in_win = (coords[:, 0] + tile_size > x0) & (coords[:, 0] < x0 + win[0]) & \
             (coords[:, 1] + tile_size > y0) & (coords[:, 1] < y0 + win[1])
    _draw_boxes(d, coords[in_win], tile_size, z_scale, np.array([x0, y0]), TILE, 1)
    _draw_boxes(d, coords[in_win & inside], tile_size, z_scale, np.array([x0, y0]), CENTRED, 2)
    if before is not None:
        draw_geom(d, before, z_scale, np.array([x0, y0]), BEFORE, 2)
    draw_geom(d, tissue, z_scale, np.array([x0, y0]), TISSUE, 3)
    for g, ps in groups.items():
        for p in ps:
            draw_geom(d, p, z_scale, np.array([x0, y0]), colours[g], 3)
    draw_scale_bar(d, zoom.size, mpp, z_scale)

    legend = 18 * (len(groups) + 2)
    out = Image.new("RGB", (thumb.width + zoom.width + 10, max(thumb.height, zoom.height) + legend), "white")
    out.paste(thumb, (0, legend))
    out.paste(zoom, (thumb.width + 10, legend))
    d = ImageDraw.Draw(out)
    d.text((4, 2), f"{slide_path.name}   tissue: green   before artifact removal: cyan   "
                   f"tiles centred inside an outline: yellow   "
                   f"zoom window: blue   tile side {tile_size:g} level-0 px", fill="black")
    for i, g in enumerate(groups, start=1):
        d.text((4, 2 + 18 * i), f"outline: {g}", fill=colours[g])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", required=True, choices=["tiger", "camelyon16"])
    args = parser.parse_args(argv)
    cfg = load_config()
    o = cfg["qc_overlay"]
    rule = o["cohorts"][args.cohort]
    slides_path = cfg.output("manifests") / rule["slides"]
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    t = cfg["trident"]
    grid = t["grids"][rule["grid"]]
    grid_dir = coords_dir_name(grid["mag"], grid["patch_size"], t["patching"]["overlap"])
    out_dir = cfg.output("qc") / "overlay" / args.cohort
    out_dir.mkdir(parents=True, exist_ok=True)

    before_root = cfg.output("qc") / "trident_before_artifacts"
    jobs = {stem: job for job in plan_jobs(slides, cfg.output("trident"), job_subdirs(cfg["cohorts"]),
                                           cfg["pixel_size_overrides"]) for stem in job.stems}
    rows, inputs = [], [slides_path]
    for r in slides.itertuples():
        job = jobs[Path(r.path).stem]
        xml = xml_path(cfg, r)
        h5 = job.job_dir / grid_dir / "patches" / f"{Path(r.path).stem}_patches.h5"
        geojson = job.job_dir / "contours_geojson" / f"{Path(r.path).stem}.geojson"
        before_geojson = before_root / job.job_dir.relative_to(cfg.output("trident")) / geojson.relative_to(job.job_dir)
        inputs += [xml, h5, geojson] + ([before_geojson] if before_geojson.is_file() else [])
        groups = {g: ps for g, ps in sorted(read_asap(xml).items()) if g not in o["skip_groups"]}
        colours = {g: COLOURS[i % len(COLOURS)] for i, g in enumerate(groups)}
        tissue = read_tissue(geojson)
        before = read_tissue(before_geojson) if before_geojson.is_file() else None
        coords, size = read_tiles(h5)
        mpp = r.mpp_x if not pd.isna(r.mpp_x) else given_mpp(cfg["pixel_size_overrides"], r.cohort, r.slide_id, None)
        for g, ps in groups.items():
            rows.append({"cohort": r.cohort, "slide_id": r.slide_id, "subset": getattr(r, "subset", ""),
                         "site": r.site, "grid": rule["grid"], "group": g, "n_polygons": len(ps),
                         "outline_area_mm2": union_all(ps).area * mpp ** 2 / 1e6,
                         **alignment_stats(ps, coords, size, tissue, before),
                         "n_tiles": len(coords), "patch_size_level0": size, "tile_side_um": size * mpp})
        render(Path(r.path), groups, colours, tissue, before, coords, size, mpp, o).save(out_dir / f"{r.slide_id}.png")
        print(f"{r.slide_id}: {out_dir / (r.slide_id + '.png')}", flush=True)

    table = pd.DataFrame(rows)
    out = out_dir / "alignment.tsv"
    table.to_csv(out, sep="\t", index=False, float_format="%.4g")
    write_provenance(out, inputs=inputs, config_path=cfg.path)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
