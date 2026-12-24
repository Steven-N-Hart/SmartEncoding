"""The test bags of arms A1, A2, A3, A4, A5 and A7 for the external cohorts.

`aim1.select.make_bags` makes the bags of TCGA-BRCA and CAMELYON. It has no rule for an external
cohort, so this file adds one and changes nothing in it: it uses the arms, the budgets, the side
data and the bag store of `make_bags`, with the bag, exclusion and detector rules of an external
cohort. Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.select.make_bags_external score --cohorts cptac_brca
    OMP_NUM_THREADS=1 uv run python -m aim1.select.make_bags_external bags --cohorts bcnb cptac_brca --workers 48

The bags of a cohort:

- bcnb: one bag for each retained slide of the official test split (`design_choices.bcnb_split`;
  `annotations.detector.bcnb_split_dir`), because the detector learns from the other splits (A4 is scored
  on the test split only);
- cptac_brca: one bag for each labeled patient, with all the retained slides of the patient;
- herohe: one bag for each retained slide. The packed index names a slide by its slide_id (`Training_1`),
  while Trident names its files by stem (`1`, and the same stem is in Training and Test). `slide_roots` makes
  the links that let `make_bags` read the files by slide_id.

The retained slides are those of the manifest without the slides that the exclusions table marks `excluded`
(`batch4a.exclusions`; `--exclusions` gives another table, for HEROHE). A4 uses the final detector fit for every
bag, because no external bag belongs to a fold. The final-fit scores of BCNB are in `paths.outputs.detector`.
Those of another cohort are made by `score`, from the packed CTransPath-CHIEF cache, and written
to `paths.outputs.final_models`/detector/<cohort>/final.npy.

Outputs: as `make_bags`, in `paths.outputs.bags`/<cohort>/. `bags.tsv` has `outer_fold` -1 for every slide
(no fold) and a `split` column. A grid without a packed cache of any of its encoders is made from
the coordinate files: the row of a tile is its row in the coordinates file.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from aim1.annotations.bcnb import read_split
from aim1.config import load_config
from aim1.provenance import provenance_path, write_provenance
from aim1.qc.inputs import check_output
from aim1.select import make_bags as mb
from aim1.select.budgets import bag_budgets, bag_slides
from aim1.tiling.run_trident import coords_dir_name

FIT = "final"
COHORTS = ("bcnb", "cptac_brca", "herohe")
NO_FOLD = -1


def retained_slides(manifest: pd.DataFrame, exclusions: pd.DataFrame) -> pd.DataFrame:
    """The manifest slides that the exclusions table does not mark `excluded`."""
    gone = set(exclusions.loc[exclusions["status"] == "excluded", "slide_id"].astype(str))
    return manifest[~manifest["slide_id"].astype(str).isin(gone)]


def external_slides(cfg, cohort: str, manifest: pd.DataFrame, exclusions: pd.DataFrame) -> pd.DataFrame:
    """The slides that make the bags of an external cohort, with a `split` column."""
    if cohort not in COHORTS:
        raise ValueError(f"{cohort}: no bag rule for an external cohort; use one of {', '.join(COHORTS)}")
    slides = retained_slides(manifest, exclusions).copy()
    slides["split"] = "external"
    if cohort == "bcnb":
        split = read_split(Path(cfg["annotations"]["detector"]["bcnb_split_dir"]))
        slides["split"] = slides["slide_id"].astype(str).map(split)
        slides = slides[slides["split"] == "test"]
    elif cohort == "cptac_brca":
        labels = pd.read_parquet(cfg.output("labels") / "cptac_brca_labels.parquet")
        slides = slides[slides["patient_id"].astype(str).isin(set(labels["patient_id"].astype(str)))]
    if slides.empty:
        raise ValueError(f"{cohort}: no slides for the bags")
    return slides


def score_path(cfg, cohort: str) -> Path:
    """The final-fit scores of a cohort: BCNB's are in the detector store, the others' in the final models."""
    if cohort == "bcnb":
        return cfg.output("detector") / "scores" / "bcnb" / f"{FIT}.npy"
    return cfg.output("final_models") / "detector" / cohort / f"{FIT}.npy"


def score_cohort(cfg, cohort: str) -> Path:
    """The final-fit tumor probability of every row of the packed CTransPath-CHIEF cache of a cohort."""
    from aim1.detector.score import load_model, tumor_probability

    if cohort == "bcnb":
        raise ValueError("the final-fit scores of BCNB are in the detector store")
    det, packed = cfg.output("detector"), cfg.output("packed")
    out = check_output(cfg, score_path(cfg, cohort))
    fits = pd.read_csv(det / "fits.tsv", sep="\t").set_index("fit")
    p = tumor_probability(np.load(packed / cohort / "ctranspath.npy", mmap_mode="r"),
                          load_model(det / "fits" / f"{FIT}.npz"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, p)
    threshold = float(fits.at[FIT, "threshold"])
    write_provenance(out, inputs=[det / "fits" / f"{FIT}.npz", det / "fits.tsv", packed / cohort / "ctranspath_index.tsv"],
                     config_path=cfg.path, extra={"step": "external_final_scores", "cohort": cohort, "fit": FIT, "threshold": threshold})
    print(f"{cohort} {FIT}: {len(p)} tiles, {np.mean(p >= threshold):.3f} flagged; wrote {out}")
    return out


def slide_roots(cfg, cohort: str, slides: pd.DataFrame, job: dict) -> dict[str, Path]:
    """The folders of the Trident coordinates, the CHIEF and CARE files and the grid maps, as `make_bags` reads them.

    `make_bags` reads the file of a slide by the slide's name. A cohort whose files are named by the file
    stem, not the slide_id (HEROHE: the same stem is in Training and Test), gets links named by slide_id in
    `paths.outputs.slide_views`, which point at the files.
    """
    real = {"trident": cfg.output("trident"), "chief": cfg.output("chief"), "care": cfg.output("care"),
            "gridmaps": cfg.output("gridmaps")}
    ids = slides["slide_id"].astype(str)
    stems = slides["path"].map(lambda p: Path(p).stem) if "path" in slides else ids
    if (ids == stems).all():
        return real
    t = cfg["trident"]
    folders = [coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"]) for g in t["grids"].values()]
    views = {name: cfg.output("slide_views") / cohort / name for name in real}
    for sid, stem in zip(ids, stems):
        pairs = [("trident", Path(job[sid]) / f / "patches" / "{}_patches.h5") for f in dict.fromkeys(folders)]
        pairs += [(name, Path(job[sid]) / "{}.h5") for name in ("chief", "care", "gridmaps")]
        for name, pattern in pairs:
            source, link = real[name] / str(pattern).format(stem), views[name] / str(pattern).format(sid)
            if not source.is_file():
                raise FileNotFoundError(f"{cohort} {sid}: {source} does not exist")
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() and link.resolve() == source.resolve():
                continue
            link.symlink_to(source)
    return views


def tile_counts(cfg, grid: str, job: dict, slides: list[str], trident: Path | None = None) -> dict[str, int]:
    """The number of tiles of each slide on a grid, from the rows of its coordinates file."""
    t, g = cfg["trident"], cfg["trident"]["grids"][grid]
    folder = coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
    counts = {}
    for sl in slides:
        with h5py.File((trident or cfg.output("trident")) / job[sl] / folder / "patches" / f"{sl}_patches.h5") as f:
            counts[sl] = int(f["coords"].shape[0])
    return counts


def expected_counts(cfg, cohort: str, job: dict, slides: list[str], trident: Path | None = None) -> dict[str, dict[str, int]]:
    """The tiles of each slide on each grid: from the packed cache of an encoder of the grid when there is one
    (and then they must agree with the coordinates files), and from the coordinates files otherwise."""
    packed = cfg.output("packed") / cohort
    out = {}
    for grid, spec in cfg["trident"]["grids"].items():
        counts = tile_counts(cfg, grid, job, slides, trident)
        indexes = [packed / f"{e}_index.tsv" for e in spec["encoders"] if (packed / f"{e}_index.tsv").is_file()]
        if indexes:
            ix = pd.read_csv(indexes[0], sep="\t", dtype={"slide": str})
            cached = {r.slide: int(r.stop - r.start) for r in ix.itertuples()}
            wrong = [s for s in slides if cached.get(s) != counts[s]]
            if wrong:
                raise ValueError(f"{cohort} {grid}: {len(wrong)} slides differ between the packed cache and the "
                                 f"coordinates, for example {wrong[0]}")
        out[grid] = counts
    return out


def make_cohort(cfg, cohort: str, out_dir: Path, workers: int, max_bags: int | None, arms, exclusions_path: Path) -> None:
    t, sel = cfg["trident"], cfg["selection"]
    grids = {g: v["encoders"] for g, v in t["grids"].items()}
    grid_dirs = {g: coords_dir_name(v["mag"], v["patch_size"], t["patching"]["overlap"]) for g, v in t["grids"].items()}
    packed = cfg.output("packed") / cohort
    low_path = packed / f"{mb.LOW_ENCODER}_index.tsv"
    low = pd.read_csv(low_path, sep="\t", dtype={"slide": str})
    manifest_path = cfg.output("manifests") / f"{cohort}.tsv"
    fits_path = cfg.output("detector") / "fits.tsv"
    scores = score_path(cfg, cohort)
    manifest = pd.read_csv(manifest_path, sep="\t", dtype={"slide_id": str, "patient_id": str})
    exclusions = pd.read_csv(exclusions_path, dtype=str, keep_default_na=False)
    slides = external_slides(cfg, cohort, manifest, exclusions)
    missing = sorted(set(slides["slide_id"]) - set(low["slide"]))
    if missing:
        raise ValueError(f"{cohort}: {len(missing)} slides are not in the packed CTransPath-CHIEF cache, "
                         f"for example {missing[0]}")
    bags = bag_slides(slides, cfg["design_choices"]["bag_unit"][cohort])
    job = dict(zip(low["slide"], low["job_dir"]))
    all_slides = sorted(slides["slide_id"].astype(str))
    roots = slide_roots(cfg, cohort, slides, job)
    expected = expected_counts(cfg, cohort, job, all_slides, roots["trident"])
    thresholds = dict(pd.read_csv(fits_path, sep="\t")[["fit", "threshold"]].itertuples(index=False))
    items = [(bag, [(job[sl], sl) for sl in sl_list], FIT) for bag, sl_list in bags.items()]
    if max_bags:
        items = items[:max_bags]
    state = {
        "cohort": cohort, "grids": grids, "grid_dirs": grid_dirs, "trident": roots["trident"],
        "gridmaps": roots["gridmaps"], "chief": roots["chief"], "care": roots["care"],
        "expected": expected, "low_rows": {r.slide: (int(r.start), int(r.stop)) for r in low.itertuples()},
        "embedding_path": packed / f"{mb.LOW_ENCODER}.npy",
        "score_paths": {FIT: scores},
        "thresholds": thresholds, "budgets": dict(cfg["budgets"]), "arms": list(arms),
        "test_draws": int(cfg["seeds"]["test_draws"]), "k_max": int(sel["a3"]["k_max"]), "kmeans": dict(sel["a3"]["kmeans"]),
    }
    print(f"{cohort}: {len(items)} bags, {sum(len(it[1]) for it in items)} slides, arms {', '.join(arms)}, "
          f"{workers} workers", flush=True)

    out_dir.mkdir(parents=True)
    store, slide_rows, cells, flagged = mb.BagStore(out_dir), [], [], []
    split = dict(zip(slides["slide_id"].astype(str), slides["split"]))
    with mp.get_context("spawn").Pool(workers, initializer=mb._init, initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap(mb.bag_rows, items, chunksize=1), 1):
            for key, (d, sp, row) in sorted(r["selections"].items()):
                store.add(key, r["bag"], r["slides"], d, sp, row)
            for j, sl in enumerate(r["slides"]):
                slide_rows.append({"bag": r["bag"], "slide": sl, "split": split[sl], "outer_fold": NO_FOLD, "a4_fit": FIT,
                                   **{f"N_{g}": r["sizes"][g][j] for g in grids}})
            cells += r["cells"]
            flagged += r["flagged"]
            if i % 100 == 0 or i == len(items):
                print(f"{cohort}: {i} of {len(items)} bags", flush=True)
    parquets = store.close()

    index_paths = [p for e in {e for es in grids.values() for e in es} if (p := packed / f"{e}_index.tsv").is_file()]
    inputs = [manifest_path, exclusions_path, fits_path, *index_paths, provenance_path(packed / f"{mb.LOW_ENCODER}.npy"),
              scores, provenance_path(cfg.output("chief")), provenance_path(cfg.output("care")),
              cfg.output("gridmaps") / f"{cohort}_grid_maps.tsv"]
    if cohort == "bcnb":
        inputs += [Path(cfg["annotations"]["detector"]["bcnb_split_dir"]) / "test_id.txt"]
    if cohort == "cptac_brca":
        inputs += [cfg.output("labels") / "cptac_brca_labels.parquet"]
    extra = {"step": "external_bags", "cohort": cohort, "bags": len(items), "arms": list(arms),
             "budgets": state["budgets"], "test_draws": state["test_draws"], "selection": dict(sel),
             "parquet_files": len(parquets), "fit": FIT, "exclusions": str(exclusions_path)}
    tables = [(out_dir / "bags.tsv", pd.DataFrame(slide_rows))]
    if "A2" in arms:
        c = pd.DataFrame(cells)
        tables += [(out_dir / g / "A2" / "cells.tsv", c[c["grid"] == g].drop(columns="grid")) for g in grids]
    if "A4" in arms:
        f = pd.DataFrame(flagged)
        tables += [(out_dir / g / "A4" / "flagged.tsv", f[f["grid"] == g].drop(columns="grid")) for g in grids]
    for path, table in tables:
        table.to_csv(path, sep="\t", index=False, float_format="%.6g")
        write_provenance(path, inputs=inputs, config_path=cfg.path, extra=extra)
    write_provenance(out_dir, inputs=inputs, config_path=cfg.path, extra=extra)
    if "A4" in arms:
        f = pd.DataFrame(flagged)
        print(f"{cohort}: share of short A4 bags (fewer flagged tiles than b), by budget:")
        order = [name for name, _ in bag_budgets(10**6, state["budgets"])]
        print(f.groupby(["budget", "grid"])["short"].mean().unstack().reindex(order).round(3).to_string())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score", help="the final-fit tumor scores of the packed CTransPath-CHIEF cache")
    s.add_argument("--cohorts", nargs="+", required=True, choices=[c for c in COHORTS if c != "bcnb"])
    b = sub.add_parser("bags", help="the bag index store")
    b.add_argument("--cohorts", nargs="+", required=True, choices=COHORTS)
    b.add_argument("--arms", nargs="+", default=list(mb.ARMS), choices=mb.ARMS)
    b.add_argument("--workers", type=int, default=32)
    b.add_argument("--exclusions", help="the exclusions table (default: batch4a.exclusions)")
    b.add_argument("--bags", type=int, help="only the first n bags of each cohort (a test run; give --out)")
    b.add_argument("--out", help="output directory (default: paths.outputs.bags)")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.command == "score":
        for cohort in args.cohorts:
            score_cohort(cfg, cohort)
        return 0
    if args.bags and not args.out:
        parser.error("a test run with --bags needs --out, so that the store keeps its version directory")
    root = Path(args.out) if args.out else cfg.output("bags")
    exclusions = Path(args.exclusions) if args.exclusions else Path(cfg["batch4a"]["exclusions"])
    outs = {c: check_output(cfg, root / c) for c in args.cohorts}
    for cohort, out in outs.items():
        make_cohort(cfg, cohort, out, args.workers, args.bags, args.arms, exclusions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
