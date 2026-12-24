"""Estimate the pixel size of slides whose files give none, from nuclear size.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.qc.estimate_mpp

For each slide, the script samples tissue crops at full resolution (with
`candidate_crops`, it keeps the `crops_per_slide` crops richest in hematoxylin,
which are mostly lymphocyte-rich), and finds the
scale at which the scale-normalised Laplacian of Gaussian of the hematoxylin
channel responds most. That scale gives a characteristic nuclear diameter in
pixels, and it changes in exact proportion to the pixel size, so no nucleus has to
be segmented. Calibration slides with a known pixel size give the diameter in µm;
a slide's estimate is that diameter divided by its own diameter in pixels.

Calibration: every TCGA-BRCA OL slide with a pixel size, plus seeded slides from
other sites. Targets: the TCGA-BRCA slides without a pixel size, and seeded BCNB
slides. Output: `paths.outputs.qc`/pixel_size_estimates.tsv, with provenance.
Constants: `pixel_size_estimation` in configs/aim1.yaml.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_laplace
from skimage.color import rgb2hed

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.readers import open_slide


def blob_diameter_px(crops: list[np.ndarray], sigmas: np.ndarray, percentile: float = 99) -> float:
    """Characteristic blob diameter in pixels: 2·√2·σ at the peak of the median
    scale-normalised LoG response (a disk of radius r peaks at σ = r/√2)."""
    curves = []
    for rgb in crops:
        hem = rgb2hed(rgb)[..., 0]
        curves.append([np.percentile(-(s ** 2) * gaussian_laplace(hem, s), percentile) for s in sigmas])
    sigma = sigmas[int(np.argmax(np.median(curves, axis=0)))]
    return float(2 * np.sqrt(2) * sigma)


def densest(crops: list[np.ndarray], k: int) -> list[np.ndarray]:
    """The k crops with the largest hematoxylin-rich fraction. These are mostly
    lymphocyte-rich, and lymphocyte nuclei have about the same size on every slide."""
    def density(rgb):
        hem = rgb2hed(rgb)[..., 0]
        return float((hem > np.percentile(hem, 50) + 0.03).mean())
    return sorted(crops, key=density, reverse=True)[:k]


def sample_crops(reader, rng: np.random.Generator, p: dict) -> list[np.ndarray]:
    w, h = reader.dimensions
    n = p["crop_px"]
    t = reader.thumb((1024, 1024)).astype(int)
    sx, sy = w / t.shape[1], h / t.shape[0]
    ys, xs = np.nonzero((t.max(2) - t.min(2)) > p["tissue_threshold"])
    want = p.get("candidate_crops", p["crops_per_slide"])
    crops = []
    for _ in range(want * 6):
        if len(crops) >= want or not len(xs):
            break
        k = rng.integers(len(xs))
        x, y = int(xs[k] * sx) - n // 2, int(ys[k] * sy) - n // 2
        if x < 0 or y < 0 or x + n > w or y + n > h:
            continue
        rgb = reader.crop(x, y, n)
        if ((rgb.max(2).astype(int) - rgb.min(2)) > p["tissue_threshold"]).mean() >= p["min_tissue_fraction"]:
            crops.append(rgb)
    return densest(crops, p["crops_per_slide"]) if "candidate_crops" in p else crops


def main() -> int:
    cfg = load_config()
    p = cfg["pixel_size_estimation"]
    sigmas = np.geomspace(p["sigmas"]["min"], p["sigmas"]["max"], p["sigmas"]["n"])
    manifests = cfg.output("manifests")
    tcga = pd.read_csv(manifests / "tcga_brca.tsv", sep="\t")
    bcnb = pd.read_csv(manifests / "bcnb.tsv", sep="\t", dtype={"slide_id": str})

    known = tcga[tcga["mpp_x"].notna()]
    slides = pd.concat([
        known[known["site"] == "OL"].assign(group="calibration (OL)"),
        known[known["site"] != "OL"].sample(p["calibration_other_sites"], random_state=p["seed"])
        .assign(group="calibration (other sites)"),
        tcga[tcga["mpp_x"].isna()].assign(group="target"),
        bcnb.sample(p["bcnb_slides"], random_state=p["seed"]).assign(group="target"),
    ])
    rng = np.random.default_rng(p["seed"])
    rows = []
    for r in slides.itertuples():
        reader = open_slide(r.path)
        crops = sample_crops(reader, rng, p)
        d = blob_diameter_px(crops, sigmas, p["response_percentile"]) if crops else np.nan
        rows.append({"group": r.group, "cohort": r.cohort, "slide_id": r.slide_id,
                     "file_mpp": r.mpp_x, "crops": len(crops), "diameter_px": d})
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    cal = df[df["group"].str.startswith("calibration") & df["diameter_px"].notna()]
    diameter_um = float((cal["diameter_px"] * cal["file_mpp"]).median())
    df["mpp_estimate"] = diameter_um / df["diameter_px"]
    df["estimate_over_file"] = df["mpp_estimate"] / df["file_mpp"]
    out = cfg.output("qc") / "pixel_size_estimates.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=[manifests / "tcga_brca.tsv", manifests / "bcnb.tsv"], config_path=cfg.path,
                     extra={"calibration_diameter_um": diameter_um})

    ratio = df.loc[cal.index, "estimate_over_file"]
    print(f"\ncalibration diameter {diameter_um:.2f} µm from {len(cal)} slides; "
          f"estimate / file pixel size: median {ratio.median():.2f}, "
          f"middle 80% {ratio.quantile(.1):.2f}-{ratio.quantile(.9):.2f}, range {ratio.min():.2f}-{ratio.max():.2f}")
    for cohort, g in df[df["group"] == "target"].groupby("cohort"):
        e = g["mpp_estimate"].dropna()
        print(f"{cohort}: {len(e)} of {len(g)} slides measured; estimate median {e.median():.2f} µm, "
              f"range {e.min():.2f}-{e.max():.2f}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
