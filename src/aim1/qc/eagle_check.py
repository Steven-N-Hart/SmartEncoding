"""Check the stored EAGLE tiles and embeddings of each slide.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.qc.eagle_check --out $W/qc/v3/eagle_check.tsv
    uv run python -m aim1.qc.eagle_check --out $W/qc/v3/eagle_check_cptac_brca.tsv --cohorts cptac_brca

It reads `eagle_heads.features`/<cohort>.h5 (one group for each slide) and the STAMP files of the run
(`eagle_run.output`), and changes neither. An external cohort (`eagle_external`) has its own run directory, with its
file and STAMP files in it. For each slide of the bag store of a cohort it checks that:

- the cohort file has a group for the slide, and no group for another slide (a slide of
  `eagle_external.skipped_slides` is not checked, and it must not have a group);
- the group has `min(25, N)` tiles (a slide with fewer than 25 keeps all of them), with a one-row-per-tile
  `coords`, `tile_indices` and `attention`, and an `embedding` of `eagle_run.embedding_dim` values, all finite and
  with a non-zero embedding;
- the tile indices are different, in `0..N-1` of the slide's CTransPath tile file, and give the stored
  coordinates there;
- the attention is not increasing, as the top tiles of a ranking;
- the coordinates lie inside the cached image at 2.0 um per pixel;
- the attributes give the slide, its patient in the manifest, the selection unit, the pixel size and the tile size;
- the provenance file of the cohort file exists.

It does not run CHIEF again, so it does not check that the 25 tiles are the top 25 of the slide.
The exit status is 1 if a slide fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from aim1.config import load_config
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output

Image.MAX_IMAGE_PIXELS = None   # the cached images are ours; only the size is read


def tile_file(run: Path, cohort: str, slide: str) -> Path:
    """The STAMP CTransPath tile file of a slide (`feats`, `coords`)."""
    found = sorted((run / "tile_features" / "2mpp" / cohort / "ctranspath").glob(f"*/{slide}.h5"))
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} tile files for {cohort} {slide}")
    return found[0]


def check_slide(group: h5py.Group, slide: str, patient: str, tiles: Path, image: Path, run: dict) -> dict:
    """One row of checks for a slide; a check that cannot run is False."""
    row = {"slide": slide}
    with h5py.File(tiles) as f:
        coords_all = f["coords"][:]
    n = len(coords_all)
    want = min(run["tiles"], n)
    names = ("coords", "tile_indices", "attention", "embedding")
    present = all(k in group for k in names)
    row["n_tiles"], row["n_stored"] = n, int(group["tile_indices"].shape[0]) if present else -1
    if not present:
        return row | {"passes": False}
    coords, idx, att, emb = (group[k][:] for k in names)
    row["tile_count"] = bool(len(idx) == want and coords.shape == (want, 2) and att.shape == (want,)
                             and emb.shape == (run["embedding_dim"],))
    row["finite"] = bool(np.isfinite(att).all() and np.isfinite(emb).all() and np.abs(emb).sum() > 0)
    in_range = bool(((idx >= 0) & (idx < n)).all())
    row["indices_valid"] = bool(in_range and len(np.unique(idx)) == len(idx))
    row["coords_match"] = bool(in_range and np.array_equal(coords_all[idx], coords))
    row["ranked"] = bool((np.diff(att) <= 0).all())
    with Image.open(image) as im:
        w, h = im.size
    row["inside_image"] = bool((coords >= 0).all() and (coords[:, 0] + run["tile_size"] <= w).all()
                               and (coords[:, 1] + run["tile_size"] <= h).all())
    a = group.attrs
    row["attributes"] = bool(a.get("slide_id") == slide and a.get("patient_id") == patient
                             and a.get("selection_unit") == run["selection_unit"] and float(a.get("mpp", 0)) == run["mpp"]
                             and int(a.get("tile_size", 0)) == run["tile_size"])
    checks = ["tile_count", "finite", "indices_valid", "coords_match", "ranked", "inside_image", "attributes"]
    row["passes"] = all(row[c] for c in checks)
    return row


def run_of(cfg, cohort: str) -> tuple[Path, Path]:
    """The output directory of the EAGLE run that has a cohort, and the cohort file in it: the external run
    (`eagle_external.output`) for an external cohort, and the main run (`eagle_run.output`) for the others."""
    external = cfg["eagle_external"]["output"]
    if cohort in external:
        root = Path(external[cohort])
        return root, root / "output/features/2mpp/eagle" / f"{cohort}.h5"
    return Path(cfg["eagle_run"]["output"]), Path(cfg["eagle_heads"]["features"]) / f"{cohort}.h5"


def check_cohort(cfg, cohort: str) -> pd.DataFrame:
    run = dict(cfg["eagle_run"])
    root, store = run_of(cfg, cohort)
    bag_slides = pd.read_csv(cfg.output("bags") / cohort / "bags.tsv", sep="\t", dtype=str)["slide"]
    # A slide of `eagle_external.skipped_slides` is not run: it is not expected, so a
    # group for it in the cohort file counts as another slide.
    skipped = set(cfg["eagle_external"].get("skipped_slides", {}).get(cohort, []))
    if skipped - set(bag_slides):
        raise ValueError(f"{cohort}: skipped slides that are not in the bag store: {sorted(skipped - set(bag_slides))}")
    bag_slides = bag_slides[~bag_slides.isin(skipped)]
    manifest = pd.read_csv(cfg.output("manifests") / f"{cohort}.tsv", sep="\t", dtype=str)
    patient = dict(zip(manifest["slide_id"], manifest["patient_id"]))
    rows = []
    with h5py.File(store) as f:
        extra = sorted(set(f.keys()) - set(bag_slides))
        for slide in sorted(set(bag_slides)):
            if slide not in f:
                rows.append({"cohort": cohort, "slide": slide, "in_store": False, "passes": False})
                continue
            image = root / "cache" / "images" / cohort / slide / "slide.jpg"
            rows.append({"cohort": cohort, "in_store": True,
                         **check_slide(f[slide], slide, patient[slide], tile_file(root, cohort, slide), image, run)})
    table = pd.DataFrame(rows)
    table["no_other_slide"] = not extra
    table["provenance_file"] = provenance_path(store).is_file()
    table["passes"] = table["passes"] & table["no_other_slide"] & table["provenance_file"]
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the new check table (TSV)")
    parser.add_argument("--cohorts", nargs="+", default=None)
    args = parser.parse_args(argv)
    cfg = load_config()
    out = check_output(cfg, args.out)
    cohorts = args.cohorts or cfg["eagle_run"]["pilot_cohorts"]
    table = pd.concat([check_cohort(cfg, c) for c in cohorts], ignore_index=True)
    table.to_csv(out, sep="\t", index=False)
    inputs = [run_of(cfg, c)[1] for c in cohorts]
    step = "eagle_check_external" if all(c in cfg["eagle_external"]["output"] for c in cohorts) else "eagle_check"
    write_provenance(out, inputs=inputs, config_path=cfg.path, extra={"step": step, "cohorts": cohorts})
    for c, t in table.groupby("cohort"):
        print(f"{c}: {int(t['passes'].sum())} of {len(t)} slides pass")
    print("wrote", out)
    return 0 if table["passes"].all() else 1


if __name__ == "__main__":
    sys.exit(main())
