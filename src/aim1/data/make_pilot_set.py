"""Make the pilot set of 50 slides.

Run from the root of the repository, after `source configs/env.sh`, when the
manifests exist (`python -m aim1.data.build_manifest`):

    uv run python -m aim1.data.make_pilot_set

    uv run python -m aim1.data.make_pilot_set --tiger    # the 5 TIGER slides
    uv run python -m aim1.data.make_pilot_set --lesions  # 5 CAMELYON16 tumor slides

It writes `pilot_set.tsv` (or `tiger_pilot.tsv`, `camelyon16_lesion_pilot.tsv`),
with a provenance file, next to the manifests. It does not replace an existing
pilot set unless you add `--force`: a rebuilt manifest changes the draw.
The seed is `pilot_set.seed` in configs/aim1.yaml. Each cohort has its own
random stream, so a draw does not depend on the order of the cohorts or rows.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance

PILOT_COLUMNS = ("cohort", "slide_id", "patient_id", "site", "path", "mpp_x", "selection")
PILOT_COHORTS = ("tcga_brca", "camelyon16", "camelyon17", "cptac_brca", "herohe", "bcnb")
TIGER_SUBSETS = ("wsibulk", "wsirois")


def _rng(seed: int, cohort: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(cohort.encode())]))


def _draw(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n > len(df):
        raise ValueError(f"Cannot draw {n} slides from {len(df)}")
    return df.iloc[np.sort(rng.choice(len(df), size=n, replace=False))]


def _tag(df: pd.DataFrame, selection: str) -> pd.DataFrame:
    return df.assign(selection=selection)


def _tcga(m: pd.DataFrame, rule: dict, rng: np.random.Generator) -> pd.DataFrame:
    by_size = m.sort_values(["file_size", "slide_id"])
    fixed = [_tag(by_size.iloc[[0]], "smallest slide by file size"),
             _tag(by_size.iloc[[-1]], "largest slide by file size")]
    counts = m.groupby("patient_id").size()
    multi = sorted(counts[counts > 1].index)
    patient = multi[rng.integers(len(multi))]
    fixed.append(_tag(m[m["patient_id"] == patient], "patient with more than one slide"))
    fixed = pd.concat(fixed).drop_duplicates("slide_id", keep="first")
    rest = m[~m["slide_id"].isin(fixed["slide_id"])]
    for _ in range(100):
        drawn = _tag(_draw(rest, rule["slides"] - len(fixed), rng), "random")
        pilot = pd.concat([fixed, drawn])
        if pilot["site"].nunique() >= rule["min_sites"]:
            return pilot
    raise RuntimeError(f"No TCGA-BRCA draw covers {rule['min_sites']} sites")


def _camelyon16(m: pd.DataFrame, labels: pd.DataFrame, rule: dict, rng: np.random.Generator) -> pd.DataFrame:
    cls = m["slide_id"].map(dict(zip(labels["image"].str.replace(r"\.tif$", "", regex=True), labels["class"])))
    micro = _tag(_draw(m[cls == "micro"], 1, rng), "tumor slide with a micrometastasis")
    tumor = m[(cls != "negative") & ~m["slide_id"].isin(micro["slide_id"])]
    tumor = _tag(_draw(tumor, rule["tumor"] - 1, rng), "tumor slide")
    normal = _tag(_draw(m[cls == "negative"], rule["normal"], rng), "normal slide")
    return pd.concat([micro, tumor, normal])


def _camelyon17(m: pd.DataFrame, rule: dict, rng: np.random.Generator) -> pd.DataFrame:
    per_center = [_tag(_draw(m[m["site"] == site], 1, rng), f"one slide of center {site}")
                  for site in sorted(m["site"].unique())]
    per_center = pd.concat(per_center)
    rest = m[~m["slide_id"].isin(per_center["slide_id"])]
    return pd.concat([per_center, _tag(_draw(rest, rule["slides"] - len(per_center), rng), "random")])


def select_pilot(manifests: dict[str, pd.DataFrame], c16_labels: pd.DataFrame, rules: dict, seed: int) -> pd.DataFrame:
    parts = []
    for cohort in PILOT_COHORTS:
        m = manifests[cohort].sort_values("slide_id").reset_index(drop=True)
        rng, rule = _rng(seed, cohort), rules[cohort]
        if cohort == "tcga_brca":
            part = _tcga(m, rule, rng)
        elif cohort == "camelyon16":
            part = _camelyon16(m, c16_labels, rule, rng)
        elif cohort == "camelyon17":
            part = _camelyon17(m, rule, rng)
        else:
            if cohort == "herohe":
                # Only slides whose data folder is complete.
                m = m[~m["notes"].fillna("").str.startswith("incomplete download")]
            part = _tag(_draw(m, rule["slides"], rng), "random")
        parts.append(part)
    pilot = pd.concat(parts)
    return pilot.loc[:, list(PILOT_COLUMNS)].reset_index(drop=True)


def select_tiger_pilot(m: pd.DataFrame, rule: dict, seed: int) -> pd.DataFrame:
    """TIGER slides from the given centers, at least one of each center in each subset."""
    m = m[m["site"].isin(rule["sites"])].sort_values("slide_id").reset_index(drop=True)
    rng = _rng(seed, "tiger")
    parts = []
    for subset in TIGER_SUBSETS:
        s = m[m["subset"] == subset]
        per_site = pd.concat([_tag(_draw(s[s["site"] == site], 1, rng), f"one {subset} slide of center {site}")
                              for site in sorted(rule["sites"])])
        rest = s[~s["slide_id"].isin(per_site["slide_id"])]
        parts += [per_site, _tag(_draw(rest, rule[subset] - len(per_site), rng), "random")]
    return pd.concat(parts).loc[:, [*PILOT_COLUMNS, "subset"]].reset_index(drop=True)


def select_lesion_pilot(pilot: pd.DataFrame, c16: pd.DataFrame, annotated: set[str], n: int, seed: int) -> pd.DataFrame:
    """The pilot's CAMELYON16 tumor slides, then seeded tumor slides with an outline file."""
    tumor = pilot[(pilot["cohort"] == "camelyon16") & pilot["selection"].str.startswith("tumor slide")]
    tumor = tumor[tumor["slide_id"].isin(annotated)]
    rest = c16[c16["slide_id"].isin(annotated) & ~c16["slide_id"].isin(tumor["slide_id"])]
    rest = rest.sort_values("slide_id").reset_index(drop=True)
    extra = _tag(_draw(rest, n - len(tumor), _rng(seed, "camelyon16 lesions")), "tumor slide with an outline file")
    return pd.concat([tumor, extra]).loc[:, list(PILOT_COLUMNS)].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="replace an existing pilot set")
    parser.add_argument("--tiger", action="store_true", help="make the TIGER slides of the outline check")
    parser.add_argument("--lesions", action="store_true", help="make the CAMELYON16 slides of the lesion check")
    args = parser.parse_args(argv)
    cfg = load_config()
    out_dir = cfg.output("manifests")
    out = out_dir / ("tiger_pilot.tsv" if args.tiger else "camelyon16_lesion_pilot.tsv" if args.lesions else "pilot_set.tsv")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. Add --force to replace it.")
    if args.lesions:
        rule = cfg["lesion_pilot"]
        paths = [out_dir / "pilot_set.tsv", out_dir / "camelyon16.tsv"]
        pilot, c16 = (pd.read_csv(p, sep="\t", dtype={"slide_id": str}) for p in paths)
        xml_dir = Path(cfg["cohorts"]["camelyon16"]["annotation_dir"])
        annotated = {p.stem for p in xml_dir.glob("*.xml")}
        lesions = select_lesion_pilot(pilot, c16, annotated, rule["slides"], rule["seed"])
        lesions.to_csv(out, sep="\t", index=False)
        write_provenance(out, inputs=paths, config_path=cfg.path)
        print(lesions.to_string(index=False))
        return 0
    if args.tiger:
        path = out_dir / "tiger.tsv"
        rule = cfg["tiger_pilot"]
        pilot = select_tiger_pilot(pd.read_csv(path, sep="\t", dtype={"slide_id": str, "site": str}),
                                   rule, seed=rule["seed"])
        pilot.to_csv(out, sep="\t", index=False)
        write_provenance(out, inputs=[path], config_path=cfg.path)
        print(pilot.to_string(index=False))
        return 0
    paths = {c: out_dir / f"{c}.tsv" for c in PILOT_COHORTS}
    manifests = {c: pd.read_csv(p, sep="\t", dtype={"slide_id": str, "patient_id": str, "site": str})
                 for c, p in paths.items()}
    labels_path = cfg["cohorts"]["camelyon16"]["labels"]
    rules = cfg["pilot_set"]
    pilot = select_pilot(manifests, pd.read_csv(labels_path), rules, seed=rules["seed"])
    pilot.to_csv(out, sep="\t", index=False)
    write_provenance(out, inputs=[*paths.values(), labels_path], config_path=cfg.path)
    print(pilot.groupby("cohort").size().to_string())
    print(f"{len(pilot)} slides -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
