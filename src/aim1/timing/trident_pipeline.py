"""Fresh Trident masks and tile encoding for the timed pipelines (A0, A1, A4, A5 and A7)."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aim1.versions import check_clone
from aim1.seeds import seed


@contextmanager
def chief_directory(cfg, scratch):
    """EAGLE's CHIEF module imports this relative weight path; never edit the shared clone."""
    weights = scratch / "model_weights"
    weights.mkdir(exist_ok=True)
    path = weights / "CHIEF_pretraining.pth"
    if not path.exists():
        path.symlink_to(Path(cfg["chief"]["weight_dir"]) / path.name)
    previous = Path.cwd()
    os.chdir(scratch)
    try:
        yield
    finally:
        os.chdir(previous)


def load_chief(cfg, scratch, device):
    from aim1.chief.attention import load_chief as load
    name = "CHIEF_pretraining.pth"
    with chief_directory(cfg, scratch):
        return load(cfg["eagle"]["repo_dir"], Path(cfg["chief"]["weight_dir"]) / name,
                    cfg["chief"]["sha256"][name], device)


def mapped(values, parent, missing):
    """Map freshly computed selector scores; an absent parent is never indexed as the last tile."""
    out = np.full(len(parent), missing, dtype=np.asarray(values).dtype)
    found = parent >= 0
    out[found] = np.asarray(values)[parent[found]]
    return out


class TridentPipeline:
    def __init__(self, cfg, spec, row, scratch, aggregator, task):
        from aim1.tiling.run_trident import REGISTRY_FILES, write_local_ckpts
        from trident.patch_encoder_models.load import encoder_factory
        from trident.segmentation_models.load import segmentation_model_factory
        from aim1.train.aggregators import build

        self.cfg, self.spec, self.scratch = cfg, spec, scratch
        self.device, self.wsi = "cuda:0", None  # physical GPU is selected by UUID before importing CUDA
        self.inputs = [cfg.path, Path(__file__), Path(__file__).with_name("pipelines.py")]
        t = cfg["trident"]
        check_clone(Path(t["repo_dir"]), t["commit"], REGISTRY_FILES, ignore_filemode=True)
        write_local_ckpts(Path(t["repo_dir"]), t["local_ckpts"])
        self.grid = next(g for g, v in t["grids"].items() if spec["encoder"] in v["encoders"])
        names = {spec["encoder"]}
        if spec["arm"] in ("A4", "A5"):
            names.add("ctranspath")
        if spec["arm"] == "A7":
            names.add("conch_v15")
        self.encoders = {}
        for name in sorted(names):
            enc = encoder_factory(name).to(self.device).eval()
            expected = getattr(torch, cfg["timing"]["precision"][name])
            if enc.precision != expected:
                raise ValueError(f"{name}: Trident precision {enc.precision} differs from timing configuration")
            self.encoders[name] = enc
        s = t["segmentation"]
        self.segmenter = segmentation_model_factory(s["segmenter"], confidence_thresh=s["seg_conf_thresh"])
        self.segmenter.to(self.device).eval()
        self.penmarks = None
        if s["remove_artifacts"] or s["remove_penmarks"]:
            self.penmarks = segmentation_model_factory(
                "grandqc_artifact", remove_penmarks_only=s["remove_penmarks"] and not s["remove_artifacts"])
            self.penmarks.to(self.device).eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed("timing_head", arm=spec["arm"], bag=task))
            self.head = build(aggregator, cfg["cache_audit"]["embedding_dim"][spec["encoder"]],
                              len(cfg["training"]["tasks"][task]["classes"]),
                              cfg["training"]["aggregators"][aggregator]).to(self.device).eval()
        if spec["arm"] == "A5":
            self.chief = load_chief(cfg, scratch, self.device)
        if spec["arm"] == "A7":
            from trident.slide_encoder_models.load import encoder_factory as slide_factory
            self.care = slide_factory("care").to(self.device).eval().model.care
        if spec["arm"] == "A4":
            from aim1.detector.score import load_model
            bags_path = cfg.output("bags") / row["cohort"] / "bags.tsv"
            bags = pd.read_csv(bags_path, sep="\t", dtype=str)
            fits = bags.loc[bags.slide == row["slide_id"], "a4_fit"].unique()
            if len(fits) != 1:
                raise ValueError("Timing slide must have exactly one stored A4 fold fit")
            fits_path = cfg.output("detector") / "fits.tsv"
            fit_table = pd.read_csv(fits_path, sep="\t")
            self.threshold = float(fit_table.set_index("fit").loc[fits[0], "threshold"])
            model_path = cfg.output("detector") / "fits" / f"{fits[0]}.npz"
            self.detector = load_model(model_path)
            self.inputs.extend([bags_path, fits_path, model_path])

    def open_mask(self, row):
        from aim1.sparse.pipeline import open_slide
        from aim1.tiling.run_trident import given_mpp
        from aim1.tiling.grid_map import read_coords
        t = self.cfg["trident"]
        mpp = given_mpp(self.cfg["pixel_size_overrides"], row["cohort"], row["slide_id"], row.get("mpp_x"))
        self.wsi = open_slide(row["path"], mpp)
        s = t["segmentation"]
        self.wsi.gdf_contours = self.wsi.segment_tissue(
            self.segmenter, target_mag=self.segmenter.target_mag, holes_are_tissue=not s["remove_holes"],
            batch_size=s["seg_batch_size"], device=self.device, job_dir=None,
            num_workers=self.cfg["timing"]["num_workers"])
        if self.wsi.gdf_contours.empty:
            raise ValueError("HEST returned an empty mask")
        if self.penmarks is not None:
            # Like Processor.run_segmentation_job: the second pass is restricted
            # to the HEST contours by WSI._segment_semantic's patcher mask.
            self.wsi.gdf_contours = self.wsi.segment_tissue(
                self.penmarks, target_mag=self.penmarks.target_mag, holes_are_tissue=False,
                batch_size=self.cfg["timing"]["penmark_batch_size"], device=self.device, job_dir=None,
                num_workers=self.cfg["timing"]["num_workers"])
        if self.wsi.gdf_contours.empty:
            raise ValueError("Pen-mark removal returned an empty mask")
        grids = {self.grid}
        if self.spec["arm"] in ("A4", "A5"):
            grids.add("G256l")
        if self.spec["arm"] == "A7":
            grids.add("G256h")
        self.coords, self.xy, self.sides = {}, {}, {}
        for grid in sorted(grids):
            g = t["grids"][grid]
            self.coords[grid] = Path(self.wsi.extract_tissue_coords(
                target_mag=g["mag"], patch_size=g["patch_size"], save_coords=str(self.scratch / grid),
                **t["patching"]))
            self.xy[grid], self.sides[grid] = read_coords(self.coords[grid])
            if not len(self.xy[grid]):
                raise ValueError(f"No tiles on fresh {grid}")
        return len(self.xy[self.grid])

    def encode(self, name, grid, indices):
        from aim1.sparse.pipeline import encode_tiles
        return encode_tiles(self.wsi, self.coords[grid], indices, self.encoders[name],
                            batch_size=self.cfg["timing"]["batch_size"], device=self.device,
                            num_workers=self.cfg["timing"]["num_workers"])

    def low_mag(self):
        return self.encode("ctranspath", "G256l", np.arange(len(self.xy["G256l"]))).features

    def parents(self, grid):
        from aim1.tiling.grid_map import parent_index
        return parent_index(self.xy[self.grid], self.sides[self.grid], self.xy[grid], self.sides[grid])

    def side_data(self, low):
        arm = self.spec["arm"]
        if arm == "A1":
            return {}
        if arm == "A4":
            from aim1.detector.score import tumor_probability
            flags = tumor_probability(low, self.detector) >= self.threshold
            return {"flagged": mapped(flags, self.parents("G256l"), False)}
        if arm == "A5":
            from aim1.chief.attention import tile_attention
            score = tile_attention(self.chief, low, self.device)
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite CHIEF attention")
            return {"score": mapped(score, self.parents("G256l"), -np.inf)}
        if arm == "A7":
            from aim1.care.region_weights import care_inputs, read_regions
            features = self.encode("conch_v15", "G256h", np.arange(len(self.xy["G256h"]))).features
            regions = read_regions(self.care, *care_inputs(features, self.xy["G256h"],
                                                          self.sides["G256h"], self.device))
            scores = mapped(regions["region_weight"], regions["tile_region"], -np.inf)
            return {"score": mapped(scores, self.parents("G256h"), -np.inf)}
        raise ValueError(f"No selector for {arm}")

    def read_encode(self, indices):
        result = self.encode(self.spec["encoder"], self.grid, indices)
        if not np.isfinite(result.features).all():
            raise ValueError("Nonfinite tile embeddings")
        return result.features, result.encode_s

    @torch.inference_mode()
    def aggregate(self, features):
        logits, _ = self.head(torch.from_numpy(features).to(self.device))
        return logits.float().cpu().numpy()

    def close(self):
        if self.wsi is not None:
            self.wsi.release()
