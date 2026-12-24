"""EAGLE top tiles, coordinates and embeddings, independently per slide.

Invoke through run_eagle.sh, which checks weights, pins, output paths and GPU use.
Raw CHIEF attention ranking, the Virchow2 class token and mean follow the pinned
EAGLE main_feature_extraction.py. Selection is per slide. Crops use the original
STAMP image axes: the released transpose misaligns this STAMP version's (x, y)
coordinates.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import torch

from aim1.config import load_config


def selected_crops(image_path: Path, coords: np.ndarray, tile_size: int) -> list[Image.Image]:
    # This STAMP version records (x, y) in the original cached image.
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    crops = []
    for x, y in coords:
        x, y = int(x), int(y)
        if x < 0 or y < 0 or x + tile_size > image.width or y + tile_size > image.height:
            raise ValueError(f"Selected tile lies outside the cached image: {image_path}")
        crops.append(image.crop((x, y, x + tile_size, y + tile_size)))
    return crops


@torch.no_grad()
def extract_slide(features_path, image_path, chief, virchow, transform, device, settings):
    with h5py.File(features_path, "r") as f:
        features, coords = f["feats"][:], f["coords"][:]
    if (features.ndim != 2 or len(features) < 1 or coords.shape != (len(features), 2)
            or not np.isfinite(features).all() or not np.isfinite(coords).all()
            or not np.equal(coords, np.floor(coords)).all()):
        raise ValueError(f"Invalid STAMP features/coordinates or no tiles: {features_path}")
    k = min(settings["tiles"], len(features))   # a slide with fewer tiles keeps all of them
    result = chief(torch.tensor(features, dtype=torch.float32, device=device))
    attention = result["attention_raw"].squeeze(0).cpu()
    if attention.shape != (len(features),) or not torch.isfinite(attention).all():
        raise ValueError(f"Invalid CHIEF attention: {features_path}")
    scores, indices = torch.topk(attention, k)
    indices = indices.numpy()
    selected = coords[indices].astype(np.int64)
    crops = selected_crops(image_path, selected, settings["tile_size"])
    batch = torch.stack([transform(tile) for tile in crops]).to(device)
    with torch.inference_mode():
        if torch.device(device).type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                output = virchow(batch)
        else:
            output = virchow(batch)
        embedding = output[:, 0].mean(dim=0).cpu().numpy()
    if embedding.shape != (settings["embedding_dim"],) or not np.isfinite(embedding).all():
        raise ValueError(f"Invalid Virchow2 embedding: {features_path}")
    return {"embedding": embedding, "coords": selected, "tile_indices": indices,
            "attention": scores.numpy()}


def extract_cohort(table, feature_dir, image_dir, output_path, models, device, settings):
    rows = pd.read_csv(table, dtype=str, keep_default_na=False)
    with h5py.File(output_path, "x") as out:
        for row in rows.itertuples():
            slide = Path(row.FILENAME).stem
            result = extract_slide(feature_dir / row.FILENAME, image_dir / slide / "slide.jpg",
                                   *models, device, settings)
            group = out.create_group(slide)
            for name, values in result.items():
                group.create_dataset(name, data=values)
            group.attrs.update(patient_id=row.PATIENT, slide_id=slide, selection_unit="slide",
                               coordinate_frame="original STAMP cache image (x, y)",
                               coordinate_units="pixels", mpp=settings["mpp"],
                               tile_size=settings["tile_size"])
            print(f"{table.stem}: {slide}: {len(result['coords'])} tiles, one embedding", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    args = parser.parse_args(argv)
    cfg = load_config()
    settings = cfg["eagle_run"]
    if settings["selection_unit"] != "slide":
        raise ValueError("Independent selection per slide is required")
    if settings["cache_orientation"] != "original":
        raise ValueError("This STAMP version requires crops from the original image axes")
    # The launcher supplies these relative weight paths and sets CUDA_VISIBLE_DEVICES.
    for name in ("CHIEF_pretraining.pth", "Virchow2_pretraining.pth"):
        if not (Path("model_weights") / name).is_file():
            raise FileNotFoundError(f"Missing local {name}; use run_eagle.sh")
    source = Path(cfg["eagle"]["repo_dir"]) / "eagle/main_feature_extraction.py"
    spec = importlib.util.spec_from_file_location("released_eagle", source)
    released = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(released)
    device = torch.device(args.device)
    chief = released.load_chief_model(device)
    virchow, transform = released.load_virchow2_model(device)
    output = Path("output/features/2mpp/eagle")
    output.mkdir(parents=True, exist_ok=False)
    for table in sorted(Path("tables/slide_tables").glob("slide_table_*.csv")):
        cohort = table.stem.removeprefix("slide_table_")
        features = (Path("tile_features/2mpp") / cohort / "ctranspath" /
                    "STAMP_raw_xiyuewang-ctranspath-7c998680")
        extract_cohort(table, features, Path("cache/images") / cohort,
                       output / f"{cohort}.h5", (chief, virchow, transform), device, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
