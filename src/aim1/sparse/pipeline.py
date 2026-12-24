"""The sparse pipeline. It reads only the selected tiles of a slide and encodes them.

The cache check compares it with the cache, and the timing runs use it, so both use
this one code path. It is Trident's feature extraction (`WSI.extract_patch_features` at the pinned commit) on
the selected rows of the coordinates file only:

- the slide reader is Trident's `load_wsi`, with the pixel size that run_trident.py gives
  Trident for a slide whose file has none (`pixel_size_overrides`);
- the tiles come from Trident's `WSIPatcher`, made from the attributes of the coordinates
  file as Trident makes it, so each tile is read and resized as in the cache;
- the tile transforms are the encoder's `eval_transforms`, and the encoder comes from
  Trident's `encoder_factory` with the weights of the cache (`load_encoder`);
- the DataLoader workers and the autocast are Trident's.

The batch size is an argument, and `precision` can replace the encoder's precision
(the timing runs use each encoder in Trident's precision, so they pass none). The features
are float32, as in the cache.

Times: `read_s` is the time spent waiting for the next batch of tiles, and `encode_s` the
time in the encoder up to the copy of its output to the CPU (after a CUDA synchronize).
With DataLoader workers, the read of one batch overlaps the encoding of the batch before,
so `read_s` is the read time that encoding does not hide. With `num_workers=0`, the read
and the encoding are sequential.

    from aim1.sparse.pipeline import encode_tiles, load_encoder, open_slide
    enc = load_encoder("uni_v2", device="cuda:0")
    r = encode_tiles(open_slide(path, mpp), coords_h5, indices, enc, batch_size=64, device="cuda:0")
    r.features, r.coords, r.read_s, r.encode_s
"""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from trident import WSIPatcherDataset, load_wsi
from trident.IO import get_num_workers, read_coords

from aim1.config import load_config
from aim1.versions import check_clone
from aim1.tiling.run_trident import REGISTRY_FILES, write_local_ckpts


@dataclass
class SparseResult:
    features: np.ndarray   # (len(indices), dim), float32, in the order of `indices`
    coords: np.ndarray     # (len(indices), 2), level-0 pixels
    read_s: float
    encode_s: float


def load_encoder(name: str, device: str = "cuda:0") -> torch.nn.Module:
    """The encoder of the cache: Trident at its pinned commit, with the weights of `trident.local_ckpts`."""
    from trident.patch_encoder_models.load import encoder_factory

    t = load_config()["trident"]
    repo = Path(t["repo_dir"])
    check_clone(repo, t["commit"], REGISTRY_FILES)
    write_local_ckpts(repo, t["local_ckpts"])
    return encoder_factory(name).to(device).eval()


def open_slide(path: str | Path, mpp: float | None = None):
    """Trident's reader. Give `mpp` only for a slide whose file has no pixel size, as run_trident.py does."""
    path = Path(path)
    return load_wsi(slide_path=str(path), name=path.name, mpp=mpp)


@torch.inference_mode()
def encode_tiles(wsi, coords_path: str | Path, indices, encoder: torch.nn.Module, batch_size: int,
                 device: str = "cuda:0", precision: torch.dtype | None = None,
                 num_workers: int | None = None) -> SparseResult:
    """Read and encode the tiles at rows `indices` of the Trident coordinates file."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        raise ValueError("no tiles selected")
    attrs, coords = read_coords(str(coords_path))
    picked = coords[indices]
    patcher = wsi.create_patcher(patch_size=attrs["patch_size"], src_mag=attrs["level0_magnification"],
                                 dst_mag=attrs["target_magnification"], custom_coords=picked,
                                 coords_only=False, pil=True)
    workers = get_num_workers(batch_size, max_workers=wsi.max_workers) if num_workers is None else num_workers
    loader = DataLoader(WSIPatcherDataset(patcher, encoder.eval_transforms), batch_size=batch_size,
                        num_workers=workers, pin_memory=False,
                        multiprocessing_context=mp.get_context("fork") if workers else None)
    precision = precision or getattr(encoder, "precision", torch.float32)
    device_type = device.split(":")[0]
    sync = torch.cuda.synchronize if device_type == "cuda" else (lambda: None)

    batches, read_s, encode_s = [], 0.0, 0.0
    tiles = iter(loader)
    while True:
        t0 = time.perf_counter()
        try:
            imgs, _ = next(tiles)
        except StopIteration:
            break
        t1 = time.perf_counter()
        with torch.autocast(device_type=device_type, dtype=precision, enabled=precision != torch.float32):
            out = encoder(imgs.to(device))
        sync()
        batches.append(out.float().cpu().numpy())
        read_s += t1 - t0
        encode_s += time.perf_counter() - t1
    return SparseResult(np.concatenate(batches), picked, read_s, encode_s)
