"""The encoder record: the weights, preprocessing and cache data type of each encoder.

Run from the root of the repository, after `source configs/env.sh`, when the pilot features are extracted:

    uv run python -m aim1.features.encoder_record

For each encoder of `trident.grids`, it loads the encoder with Trident's factory, on the
CPU, as the sparse pipeline does (`aim1.sparse.pipeline.load_encoder`), and records:

- the grid, its magnification and tile size, the embedding dimension
  (`cache_audit.embedding_dim`), Trident's precision and the feature batch size;
- `transform`: Trident's eval transform (the resize, crop and normalization);
- the weights: the Hugging Face repository (`encoder_weights`) and snapshot revision in the
  shared cache, or the local file (`trident.local_ckpts.patch`); `weight_files`, the SHA-256
  of each weight file of the snapshot or the file; and `state_dict_sha256`, the SHA-256 of the
  loaded parameters and buffers (names, data types, shapes and bytes, in name order), which
  does not depend on the file format;
- `cache_dtype` and `pilot_cache_dtypes`, the data types of the pilot features files.

Output: `paths.outputs.qc`/encoder_record.tsv, with provenance. The script exits with
status 1 if a pilot features file has another data type than `cache_dtype`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import pandas as pd
import torch

from aim1.config import load_config
from aim1.features.cache_check import production_batch_size
from aim1.versions import sha256_file
from aim1.provenance import write_provenance
from aim1.tiling.run_trident import coords_dir_name, job_subdirs, plan_jobs

WEIGHT_SUFFIXES = (".bin", ".safetensors", ".pth", ".pt", ".ckpt")


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    """The SHA-256 of a state dict: each name, data type, shape and the bytes, in name order."""
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def one_line(text: str) -> str:
    return " ".join(text.split())


def weight_files(path: Path) -> dict[str, str]:
    """The SHA-256 of a weight file, or of each weight file in a folder, by name."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.suffix in WEIGHT_SUFFIXES)
    return {p.name: sha256_file(p) for p in files}


def cache_dtypes(paths: list[Path]) -> dict[str, int]:
    """How many features files have each data type."""
    found = Counter()
    for p in paths:
        with h5py.File(p) as f:
            found[str(f["features"].dtype)] += 1
    return dict(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", help="slide table of the features to check (default: the pilot set)")
    parser.add_argument("--trident-root", help="Trident outputs (default: paths.outputs.trident)")
    args = parser.parse_args(argv)
    cfg = load_config()
    t = cfg["trident"]
    cache_dtype = cfg["design_choices"]["cache_dtype"]
    slides_path = Path(args.slides) if args.slides else cfg.output("manifests") / "pilot_set.tsv"
    slides = pd.read_csv(slides_path, sep="\t", dtype={"slide_id": str})
    root = Path(args.trident_root) if args.trident_root else cfg.output("trident")
    jobs = plan_jobs(slides, root, job_subdirs(cfg["cohorts"]), cfg["pixel_size_overrides"])

    from huggingface_hub import snapshot_download
    from aim1.sparse.pipeline import load_encoder          # imports torch and Trident

    rows = []
    for grid, g in t["grids"].items():
        grid_dir = coords_dir_name(g["mag"], g["patch_size"], t["patching"]["overlap"])
        for encoder in g["encoders"]:
            local = t["local_ckpts"]["patch"].get(encoder)
            if local:
                source, revision, files = local, "", weight_files(Path(local))
            else:
                repo = cfg["encoder_weights"][encoder]
                snapshot = Path(snapshot_download(repo, local_files_only=True))
                source, revision, files = f"hf://{repo}", snapshot.name, weight_files(snapshot)
            enc = load_encoder(encoder, "cpu")
            features = [job.job_dir / grid_dir / f"features_{encoder}" / f"{stem}.h5"
                        for job in jobs for stem in job.stems]
            rows.append({"encoder": encoder, "grid": grid, "mag": g["mag"], "patch_size": g["patch_size"],
                         "embedding_dim": cfg["cache_audit"]["embedding_dim"][encoder],
                         "precision": str(getattr(enc, "precision", torch.float32)).replace("torch.", ""),
                         "feat_batch_size": production_batch_size(t["cli_defaults"]),
                         "transform": one_line(repr(enc.eval_transforms)),
                         "weights_source": source, "revision": revision,
                         "weight_files": json.dumps(files), "state_dict_sha256": state_dict_sha256(enc.state_dict()),
                         "cache_dtype": cache_dtype,
                         "pilot_cache_dtypes": json.dumps(cache_dtypes([p for p in features if p.is_file()])),
                         "pilot_features_files": sum(p.is_file() for p in features),
                         "trident_commit": t["commit"]})
            print(f"{encoder}: {rows[-1]['state_dict_sha256'][:12]}… {rows[-1]['pilot_cache_dtypes']}", flush=True)
            del enc

    table = pd.DataFrame(rows)
    out = cfg.output("qc") / "encoder_record.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=[slides_path], config_path=cfg.path, extra={"trident_root": str(root)})
    wrong = [r["encoder"] for r in rows if set(json.loads(r["pilot_cache_dtypes"])) != {cache_dtype}]
    print(f"Table: {out}")
    if wrong:
        print(f"Pilot features that are not {cache_dtype}: {', '.join(wrong)}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
