"""The timed EAGLE pipeline: original STAMP CTransPath, CHIEF top 25, Virchow2 CLS mean.

Use the STAMP environment, which has STAMP's timm dependencies.
The JPEG round trip matches the STAMP image cache, without writing an unlabelled
slide image to disk. Coordinates keep the original (x, y) orientation.
"""
from __future__ import annotations

from importlib.metadata import distribution
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch

from aim1.versions import check_clone, sha256_file
from aim1.seeds import seed
from aim1.timing.trident_pipeline import load_chief


def load_virchow2(weights, device):
    """Virchow2 in the STAMP environment (timm 0.9.8). The released loader needs timm 1.0, which has no STAMP.
    The model arguments are those of the hub config (`paige-ai/Virchow2`, `vit_huge_patch14_224`); the weights load with
    strict=True, and the output equals the released loader's on CPU in float32 (checked on 3 tiles)."""
    import timm
    from timm.data import create_transform
    from timm.layers import SwiGLUPacked
    model = timm.create_model("vit_huge_patch14_224", pretrained=False, img_size=224, init_values=1e-5, num_classes=0,
                              reg_tokens=4, mlp_ratio=5.3375, global_pool="", dynamic_img_size=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    model.load_state_dict(torch.load(weights, map_location=device), strict=True)
    transform = create_transform(input_size=(3, 224, 224), interpolation="bicubic", crop_pct=1.0,
                                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    return model.eval().to(device), transform


def top_tiles(attention, count):
    if attention.ndim != 1 or not len(attention) or not torch.isfinite(attention).all():
        raise ValueError("CHIEF attention must have one finite score per tile")
    return torch.topk(attention, min(count, len(attention))).indices.cpu().numpy()


class EaglePipeline:
    grid = "eagle"

    def __init__(self, cfg, spec, row, scratch, aggregator, task):
        from stamp.preprocessing.helpers.feature_extractors import FeatureExtractorCTP
        from aim1.train.aggregators import build
        self.cfg, self.spec, self.device = cfg, spec, "cuda:0"
        self.settings = cfg["eagle_run"]
        s = self.settings
        if s["selection_unit"] != "slide" or s["cache_orientation"] != "original":
            raise ValueError("EAGLE must select per slide with original axes")
        if spec["count"] != s["tiles"] or aggregator != "mean":
            raise ValueError("EAGLE requires its configured top-25 mean")
        installed = json.loads(distribution("stamp").read_text("direct_url.json"))
        if installed.get("vcs_info", {}).get("commit_id") != s["stamp_commit"]:
            raise ValueError("STAMP is not at the configured commit")
        if sha256_file(s["ctranspath_weights"]) != s["ctranspath_sha256"]:
            raise ValueError("Original CTransPath weights do not match")
        # models/__pycache__/ is bytecode, not source.
        check_clone(Path(cfg["eagle"]["repo_dir"]), cfg["eagle"]["commit"], ("models/__pycache__/",), ignore_filemode=True)
        self.inputs = [cfg.path, Path(__file__), Path(__file__).with_name("pipelines.py"),
                       Path(s["ctranspath_weights"]), Path(s["virchow_weights"])]
        self.ctp = FeatureExtractorCTP(s["ctranspath_weights"])
        self.ctp.init_feat_extractor(self.device)
        self.ctp.model.eval()
        self.chief = load_chief(cfg, scratch, self.device)
        if not Path(s["virchow_weights"]).is_file():
            raise FileNotFoundError(s["virchow_weights"])
        self.virchow, self.transform = load_virchow2(s["virchow_weights"], torch.device(self.device))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed("timing_head", arm="EAGLE", bag=task))
            self.head = build("mean", s["embedding_dim"], len(cfg["training"]["tasks"][task]["classes"]),
                              cfg["training"]["aggregators"]["mean"]).to(self.device).eval()
        self.image = None

    def open_mask(self, row):
        import openslide
        from stamp.preprocessing.helpers import loading_slides as loading
        from stamp.preprocessing.helpers.exceptions import MPPExtractionError
        from stamp.preprocessing.helpers.concurrent_canny_rejection import reject_background
        from aim1.eagle.prepare import configured_pixel_sizes
        size = self.settings["tile_size"]
        cores = self.settings["preprocess_cores"]
        with openslide.OpenSlide(row["path"]) as slide:
            with configured_pixel_sizes(loading, MPPExtractionError, pd.DataFrame([row]),
                                        self.cfg["pixel_size_overrides"]):
                raw = loading.load_slide(slide, target_mpp=self.settings["mpp"], cores=cores)
        buffer = BytesIO()
        Image.fromarray(raw).save(buffer, format="JPEG")
        self.jpeg = buffer.getvalue()
        background, rejected, shapes = reject_background(raw, patch_size=(size, size), step=size, cores=cores)
        canny, self.tiles, coords = loading.get_raw_tile_list(raw.shape, background, rejected, shapes)
        canny.close()
        self.coords = np.asarray(coords, dtype=np.int64)
        if not len(self.coords):
            raise ValueError("STAMP found no acceptable tiles")
        return len(self.coords)

    @torch.inference_mode()
    def low_mag(self):
        features = []
        batch_size = self.cfg["timing"]["batch_size"]
        for offset in range(0, len(self.tiles), batch_size):
            images = [Image.fromarray(tile) for tile in self.tiles[offset:offset + batch_size]]
            batch = torch.stack([self.ctp.transform(im) for im in images]).to(self.device)
            # Original STAMP: float32 CTransPath forward, float16 saved features.
            features.append(self.ctp.model(batch).half().cpu())
        return torch.cat(features).float().to(self.device)

    @torch.inference_mode()
    def eagle_select(self, low, b):
        attention = self.chief(low)["attention_raw"].squeeze(0)
        if attention.shape != (len(self.coords),):
            raise ValueError("CHIEF attention and STAMP coordinates do not align")
        return top_tiles(attention, b)

    @torch.inference_mode()
    def read_encode(self, indices):
        with Image.open(BytesIO(self.jpeg)) as source:
            self.image = source.convert("RGB")
        size = self.settings["tile_size"]
        crops = []
        for x, y in self.coords[indices]:
            if x < 0 or y < 0 or x + size > self.image.width or y + size > self.image.height:
                raise ValueError("EAGLE coordinate lies outside the original image")
            crops.append(self.image.crop((int(x), int(y), int(x + size), int(y + size))))
        batch = torch.stack([self.transform(im) for im in crops])
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = self.virchow(batch.to(self.device))
        cls = tokens[:, 0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if cls.shape != (len(indices), self.settings["embedding_dim"]) or not torch.isfinite(cls).all():
            raise ValueError("Invalid Virchow2 CLS embeddings")
        return cls, elapsed

    @torch.inference_mode()
    def aggregate(self, features):
        # The mean is taken in the encoder's dtype before the float32 task head.
        mean = features.mean(0, keepdim=True).float()
        logits, _ = self.head(mean)
        return logits.cpu().numpy()

    def close(self):
        if self.image is not None:
            self.image.close()
