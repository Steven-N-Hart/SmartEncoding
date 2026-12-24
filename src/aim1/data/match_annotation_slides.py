"""Match BCSS and TIGER annotation slides to the TCGA-BRCA manifest.

Run after sourcing configs/env.sh. Give a new output directory below $D:

    uv run python -m aim1.data.match_annotation_slides --out-dir <new directory>

The report keeps one row per annotation slide. annotation_only.tsv contains
each missing parent once, using its available whole-slide file from TIGER.
No manifest is changed. Slide IDs are compared without letter case;
patients alone are never used to identify a slide.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from aim1.config import load_config
from aim1.data.build_manifest import COLUMNS
from aim1.provenance import write_provenance

REPORT_COLUMNS = ("annotation_cohort", "annotation_slide_id", "annotation_notes", "parent_slide_id",
                  "tcga_slide_id", "processing_path", "action")


def _index(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row["slide_id"].casefold()
        if key in result:
            raise ValueError(f"Ambiguous slide ID: {row['slide_id']}")
        result[key] = row
    return result


def _bcss_key(slide_id: str) -> tuple[str, str]:
    match = re.fullmatch(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-\d+[A-Z]-\d+)?-(DX\d+)(?:\..+)?",
                         slide_id.upper())
    if not match:
        raise ValueError(f"Cannot identify the BCSS parent: {slide_id}")
    return match.group(1), match.group(2)


def match_slides(tcga: list[dict], bcss: list[dict], tiger: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return the annotation report and the distinct parents absent from TCGA.

    A missing BCSS row can name only patient and diagnostic-slide number. In
    that case require exactly one full slide ID in TIGER for that pair.
    """
    by_id = _index(tcga)
    tiger_tcga = [r for r in tiger if r["slide_id"].upper().startswith("TCGA-")]
    tiger_by_id = _index(tiger_tcga)
    report, missing = [], {}
    for source, rows in (("bcss", bcss), ("tiger", tiger_tcga)):
        for row in rows:
            key = row["slide_id"].casefold()
            parent = by_id.get(key)
            if parent is None and source == "bcss" and "." not in row["slide_id"]:
                candidates = {r["slide_id"].casefold(): r for r in [*tcga, *tiger_tcga]
                              if _bcss_key(r["slide_id"]) == _bcss_key(row["slide_id"])}
                if len(candidates) != 1:
                    raise ValueError(f"BCSS parent {row['slide_id']}: {len(candidates)} candidate slides")
                candidate = next(iter(candidates.values()))
                key = candidate["slide_id"].casefold()
                parent = by_id.get(key)
            if parent is not None:
                image = parent
                action = "use_tcga"
            else:
                image = tiger_by_id.get(key)
                if image is None:
                    raise ValueError(f"No whole-slide file for {row['slide_id']}")
                missing[key] = dict(image)
                action = "annotation_only"
            report.append({"annotation_cohort": source, "annotation_slide_id": row["slide_id"],
                           "annotation_notes": row.get("notes", ""),
                           "parent_slide_id": image["slide_id"],
                           "tcga_slide_id": parent["slide_id"] if parent else "",
                           "processing_path": image["path"], "action": action})
    return report, list(missing.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="new version directory below $D")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = Path(args.out_dir).resolve()
    if not out.is_relative_to(cfg.data_root.resolve()):
        raise ValueError("The output directory must be below $D")
    inputs = [cfg.output("manifests") / f"{name}.tsv" for name in ("tcga_brca", "bcss", "tiger")]
    tables = []
    for path in inputs:
        with path.open(newline="") as f:
            tables.append(list(csv.DictReader(f, delimiter="\t")))
    report, missing = match_slides(*tables)
    for row in report:
        if not row["processing_path"] or not Path(row["processing_path"]).is_file():
            raise ValueError(f"Missing source file for {row['annotation_slide_id']}")
    out.mkdir(parents=True, exist_ok=False)
    for name, rows, columns in (("annotation_matches.tsv", report, REPORT_COLUMNS),
                                ("annotation_only.tsv", missing, COLUMNS)):
        path = out / name
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        write_provenance(path, inputs=inputs, config_path=cfg.path,
                         extra={"step": "match_annotation_slides", "annotation_rows": len(report),
                                "annotation_only_parents": len(missing)})
    print(f"Matched {len(report)} annotation rows; {len(missing)} distinct annotation-only parents. {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
