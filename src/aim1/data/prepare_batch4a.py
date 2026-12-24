"""Filtered copies of the cohort manifests, with the slide exclusions applied.

Run after sourcing configs/env.sh. Name the cohorts, exclusions CSV and a new
output directory below $D. Only rows marked excluded are removed. Kept slides,
slides awaiting manual review and slides absent from the exclusions stay in.
This command does not extract features or change the original manifests.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output


def filter_slides(slides: pd.DataFrame, exclusions: pd.DataFrame) -> pd.DataFrame:
    """Match on cohort AND slide ID, preserving the manifest columns and order."""
    for name, table, required in (
        ("manifest", slides, {"cohort", "slide_id", "path", "mpp_x"}),
        ("exclusions", exclusions, {"cohort", "slide_id", "status"}),
    ):
        if not required.issubset(table.columns):
            raise ValueError(f"Missing columns in {name}: {sorted(required - set(table.columns))}")
        if table[["cohort", "slide_id"]].eq("").any().any():
            raise ValueError(f"Empty cohort or slide_id in {name}")
        if table.duplicated(["cohort", "slide_id"]).any():
            raise ValueError(f"Duplicate cohort/slide_id in {name}")
    unknown = set(exclusions.status) - {"excluded", "kept", "manual_review"}
    if unknown:
        raise ValueError(f"Unknown exclusion statuses: {sorted(unknown)}")
    excluded = exclusions[exclusions.status == "excluded"]
    keys = set(zip(excluded.cohort, excluded.slide_id))
    keep = [(r.cohort, r.slide_id) not in keys for r in slides.itertuples()]
    filtered = slides.loc[keep].copy()
    if filtered.empty:
        raise ValueError("No slides remain after exclusions")
    return filtered


def prepare(cfg, cohorts, exclusions_path, out_dir, *, dry_run=False):
    out = check_output(cfg, out_dir)
    exclusions_path = Path(exclusions_path)
    exclusions = pd.read_csv(exclusions_path, dtype=str, keep_default_na=False)
    if len(set(cohorts)) != len(cohorts):
        raise ValueError("Repeated cohort")
    tables, counts = [], []
    # Validate every input before creating either output.
    for cohort in cohorts:
        if Path(cohort).name != cohort or cohort in (".", ".."):
            raise ValueError(f"Invalid cohort name: {cohort}")
        source = cfg.output("manifests") / f"{cohort}.tsv"
        slides = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
        filtered = filter_slides(slides, exclusions)
        if set(slides.cohort) != {cohort}:
            raise ValueError(f"Unexpected cohort in {source}")
        count = {"cohort": cohort, "original_slides": len(slides),
                 "excluded_slides": len(slides) - len(filtered), "retained_slides": len(filtered)}
        counts.append(count)
        tables.append((source, filtered, count))
    if not dry_run:
        out.mkdir(parents=True, exist_ok=False)
        for source, filtered, count in tables:
            target = out / source.name
            filtered.to_csv(target, sep="\t", index=False, mode="x")
            write_provenance(target, inputs=[source, exclusions_path], config_path=cfg.path,
                             extra={"step": "filter_manifests_by_exclusions", **count})
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", nargs="+", required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="validate and count without writing outputs")
    args = parser.parse_args(argv)
    counts = prepare(load_config(), args.cohorts, args.exclusions, args.out_dir, dry_run=args.dry_run)
    print(pd.DataFrame(counts).to_string(index=False))
    print("Dry run: no files written." if args.dry_run else f"Input tables: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
