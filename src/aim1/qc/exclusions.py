"""List slide exclusions and their reasons in a CSV below $D.

Run after sourcing configs/env.sh:
    uv run python -m aim1.qc.exclusions

Use the completed tile-statistics and focus tables and the cohort manifests. Slides not yet measured
are not classified as failures. A missing focus score is reported to the console
for follow-up and does not by itself exclude a slide.

After the visual review, `--review <tsv>` (cohort, slide_id, decision, note) gives each
slide that waits for review the status `kept` or `excluded`. Use a new `--out`:
    uv run python -m aim1.qc.exclusions --review <decisions.tsv> --out <new table>
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from aim1.config import load_config
from aim1.provenance import write_provenance
from aim1.qc.inputs import check_output

COLUMNS = ("cohort", "slide_id", "path", "reason", "focus_score", "status")
REVIEW_STATUS = {"keep": "kept", "exclude": "excluded"}   # the status after a visual review


def index_rows(rows):
    result = {}
    for row in rows:
        key = row["cohort"], row["slide_id"]
        if key in result:
            raise ValueError(f"Repeated slide: {key}")
        result[key] = row
    return result


def exclusion_rows(stats, focus, manifests, threshold, expected_crops=None, review_below=None):
    """Return excluded slides and unresolved focus measurements, without guesses."""
    stats, focus, manifests = map(index_rows, (stats, focus, manifests))
    if stats.keys() != focus.keys():
        raise ValueError("The statistics and focus tables must cover the same slides")
    excluded, unresolved = [], []
    for key, source in manifests.items():
        reasons = []
        review_reasons = []
        measured, focused = stats.get(key), focus.get(key)
        score = focused.get("focus_score", "") if focused else ""
        if measured:
            zero = [c.removeprefix("N_") for c, value in measured.items()
                    if c.startswith("N_") and "/" not in c and value != "" and float(value) == 0]
            if zero:
                reasons.append("N=0 on " + ", ".join(zero))
            note = measured.get("note", "")
            if "mask measurement failed:" in note:
                reasons.append("segmentation/mask failure: " + note)
        if focused:
            if score and math.isfinite(float(score)):
                if float(score) < threshold:
                    reasons.append(f"focus score {score} below threshold {threshold:g}")
                elif review_below is not None and float(score) < review_below:
                    review_reasons.append(f"focus score {score} below visual-review limit {review_below:g}")
            else:
                unresolved.append({"cohort": key[0], "slide_id": key[1], "note": focused.get("note", "")})
            crops = focused.get("crops", "")
            if expected_crops is not None and crops != "" and float(crops) < expected_crops:
                review_reasons.append(f"only {float(crops):g} of {expected_crops:g} acceptable tissue crops")
                if not score or not math.isfinite(float(score)):
                    review_reasons.append("no focus score")
        note = source.get("notes", "")
        if note.startswith("same file (md5) as "):
            reasons.append("duplicate file: " + note.split(";", 1)[0])
        if reasons or review_reasons:
            if not source["path"]:
                raise ValueError(f"No slide path for {key}")
            excluded.append({"cohort": key[0], "slide_id": key[1], "path": source["path"],
                             "reason": "; ".join([*reasons, *review_reasons]), "focus_score": score,
                             "status": "excluded" if reasons else "manual_review"})
    missing = stats.keys() - manifests.keys()
    if missing:
        raise ValueError(f"Measured slides missing from the supplied manifests: {sorted(missing)}")
    return excluded, unresolved


def apply_review(rows, decisions):
    """Apply review decisions, allowing confirmation of an existing exclusion."""
    rows = [dict(r) for r in rows]
    by_key = index_rows(rows)
    for d in index_rows(decisions).values():
        key = d["cohort"], d["slide_id"]
        if d["decision"] not in REVIEW_STATUS:
            raise ValueError(f"Unknown review decision for {key}: {d['decision']!r} (keep or exclude)")
        row = by_key.get(key)
        confirms_exclusion = row is not None and row["status"] == "excluded" and d["decision"] == "exclude"
        if row is None or (row["status"] != "manual_review" and not confirms_exclusion):
            raise ValueError(f"{key} does not wait for review")
        row["status"] = REVIEW_STATUS[d["decision"]]
        row["reason"] = f"{row['reason']}; visual review: {d['decision']} ({d['note']})"
    return rows


def read_table(path, delimiter="\t"):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--focus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--review", type=Path, help="visual review decisions (keep or exclude)")
    args = parser.parse_args(argv)
    cfg = load_config()
    stats = args.stats or cfg.output("qc") / "tile_stats.tsv"
    focus = args.focus or cfg.output("qc") / "full_focus.tsv"
    out = check_output(cfg, args.out or cfg.output("qc") / "excluded_slides.csv")
    manifests = [cfg.output("manifests") / f"{name}.tsv" for name in cfg["cohorts"]]
    sources = [row for path in manifests for row in read_table(path)]
    rows, unresolved = exclusion_rows(read_table(stats), read_table(focus), sources,
                                     cfg["focus_check"]["threshold"], cfg["focus_check"]["crops"],
                                     cfg["focus_check"]["review_below"])
    if args.review:
        rows = apply_review(rows, read_table(args.review))
    for row in rows:
        if not Path(row["path"]).resolve().is_relative_to(cfg.data_root.resolve()) or not Path(row["path"]).is_file():
            raise ValueError(f"Slide file unavailable or outside $D: {row['path']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_provenance(out, inputs=[stats, focus, *manifests, *([args.review] if args.review else [])],
                     config_path=cfg.path,
                     extra={"step": "exclusions", "focus_threshold": cfg["focus_check"]["threshold"],
                            "measured_slides": len(read_table(stats)), "unresolved_focus": unresolved})
    count = {s: sum(r["status"] == s for r in rows) for s in ("excluded", "kept", "manual_review")}
    print(f"{count['excluded']} excluded slides; {count['kept']} kept after review; "
          f"{count['manual_review']} manual-review entries: {out}")
    for row in unresolved:
        print(f"Needs review, not automatically excluded: {row['cohort']} {row['slide_id']}: {row['note']}")
    print("Only the processed cohorts and manifest duplicates are covered."
          + (" The visual review is still pending." if count["manual_review"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
