"""Make one slide manifest for each cohort.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.data.build_manifest              # all cohorts
    uv run python -m aim1.data.build_manifest tcga_brca    # one cohort

It writes `<cohort>.tsv`, with a provenance file, to `paths.outputs.manifests`,
and `counts_check.tsv`, which compares the counts with the numbers that the
cohort releases state.
"""
from __future__ import annotations

import argparse
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.provenance import write_provenance

COLUMNS = (
    "cohort", "slide_id", "patient_id", "site", "path", "file_size", "md5",
    "vendor", "mpp_x", "mpp_y", "objective_power", "width", "height",
    "has_label", "subset", "notes",
)
COHORTS = ("tcga_brca", "camelyon16", "camelyon17", "cptac_brca", "herohe", "bcnb", "tiger", "bcss")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
_PIL_LIMIT_LOCK = threading.Lock()


# --- Identifiers -------------------------------------------------------------

def tcga_site(barcode: str) -> str:
    """Tissue source site: characters 6 and 7 of the barcode."""
    return barcode.split("-")[1]


def tcga_patient(barcode: str) -> str:
    return barcode[:12]


def cptac_case(file_name: str) -> str:
    return file_name.split("-")[0]


def tiger_center(file_name: str) -> str:
    if file_name.startswith("TCGA-"):
        return "TCGA"
    if file_name.startswith("TC_S01_"):
        return "RUMC"
    if re.match(r"^\d+[A-Z]*\.", file_name):
        return "JB"
    raise ValueError(f"Unknown TIGER center for {file_name}")


def tiger_patient(file_name: str) -> str:
    stem = Path(file_name).stem
    center = tiger_center(file_name)
    if center == "TCGA":
        return tcga_patient(stem)
    if center == "RUMC":
        return "_".join(stem.split("_")[:3])
    return stem


# --- Release files -----------------------------------------------------------

def read_md5_file(path: str | Path) -> dict[str, str]:
    """Map each file name in an md5sum file to its hash."""
    sums: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        md5, name = line.split(maxsplit=1)
        base = Path(name.lstrip("*")).name
        if base in sums:
            raise ValueError(f"{base} is in {path} more than one time")
        sums[base] = md5
    return sums


def _ini_section(text: str, section: str) -> dict[str, str]:
    values: dict[str, str] = {}
    inside = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            inside = line[1:-1] == section
        elif inside and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def mirax_completeness(mrxs: str | Path) -> tuple[int, int | None]:
    """(files present, files expected) for a MIRAX slide's data folder.

    The expected files are Index.dat, Slidedat.ini and the data files that
    Slidedat.ini lists. `expected` is None if Slidedat.ini is not there.
    """
    folder = Path(mrxs).with_suffix("")
    ini = folder / "Slidedat.ini"
    if not ini.is_file():
        present = sum(1 for f in folder.iterdir() if f.stat().st_size > 0) if folder.is_dir() else 0
        return present, None
    datafile = _ini_section(ini.read_text(encoding="utf-8-sig", errors="replace"), "DATAFILE")
    count = int(datafile["FILE_COUNT"])
    names = ["Index.dat", "Slidedat.ini"] + [datafile[f"FILE_{i}"] for i in range(count)]
    present = sum(1 for n in names if (folder / n).is_file() and (folder / n).stat().st_size > 0)
    return present, len(names)


def read_slide_properties(path: str | Path) -> dict:
    """Vendor, pixel size, objective power and size, from OpenSlide.

    BCNB slides are plain JPEG files, which OpenSlide cannot read. They are read
    with PIL, as Trident does, and have no pixel size.
    """
    path = Path(path)
    props = {"vendor": None, "mpp_x": None, "mpp_y": None, "objective_power": None,
             "width": None, "height": None, "notes": ""}
    if path.suffix.lower() in IMAGE_SUFFIXES:
        from PIL import Image
        # BCNB slides are larger than PIL's decompression-bomb limit. Only the
        # header is read here, so lift the limit for this call and restore it.
        with _PIL_LIMIT_LOCK:
            limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
            try:
                with Image.open(path) as img:
                    props.update(vendor=img.format.lower(), width=img.width, height=img.height)
            finally:
                Image.MAX_IMAGE_PIXELS = limit
        props["notes"] = "no pixel size in the file"
        return props

    import openslide
    try:
        with openslide.OpenSlide(str(path)) as slide:
            p = slide.properties
            props.update(
                vendor=p.get(openslide.PROPERTY_NAME_VENDOR),
                mpp_x=p.get(openslide.PROPERTY_NAME_MPP_X),
                mpp_y=p.get(openslide.PROPERTY_NAME_MPP_Y),
                objective_power=p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER),
                width=slide.dimensions[0],
                height=slide.dimensions[1],
            )
    except Exception as e:  # record the problem and continue
        props["notes"] = f"OpenSlide cannot open the slide: {type(e).__name__}: {e}"
        return props
    if props["mpp_x"] is None:
        props["notes"] = "no pixel size in the file"
    return props


# --- Cohorts -----------------------------------------------------------------

def _row(cohort, slide_id, patient_id, site, path, file_size=None, md5=None, subset="", notes=""):
    return {"cohort": cohort, "slide_id": slide_id, "patient_id": patient_id, "site": site,
            "path": str(path), "file_size": file_size, "md5": md5, "has_label": "",
            "subset": subset, "notes": notes}


def tcga_rows(c: dict) -> list[dict]:
    rows = []
    dl = pd.read_csv(c["download_manifest"], sep="\t")
    for r in dl.itertuples():
        path = Path(c["slide_dir"]) / r.file_name
        notes = []
        if not path.is_file():
            notes.append("file not on disk")
        elif path.stat().st_size != r.size:
            notes.append(f"size on disk {path.stat().st_size} differs from the download manifest")
        if "-DX" not in r.file_name:
            notes.append("not a -DX diagnostic slide")
        if tcga_patient(r.file_name) != r.case:
            notes.append(f"barcode does not match case {r.case}")
        rows.append(_row("tcga_brca", Path(r.file_name).stem, r.case, tcga_site(r.file_name),
                         path, int(r.size), r.md5, notes="; ".join(notes)))
    return rows


def camelyon16_rows(c: dict) -> list[dict]:
    sums = read_md5_file(c["checksums"])
    ref = pd.read_csv(c["labels"])
    rows = []
    for r in ref.itertuples():
        path = Path(c["slide_dir"]) / r.image
        stem = Path(r.image).stem
        rows.append(_row("camelyon16", stem, stem, f"C16-{r.center}", path,
                         path.stat().st_size if path.is_file() else None, sums.get(r.image),
                         notes="" if path.is_file() else "file not on disk"))
    return rows


def camelyon17_rows(c: dict) -> list[dict]:
    sums = read_md5_file(c["checksums"])
    stages = pd.read_csv(c["labels"])
    rows = []
    for r in stages[stages["patient"].str.endswith(".tif")].itertuples():
        path = Path(c["slide_dir"]) / r.patient
        stem = Path(r.patient).stem
        rows.append(_row("camelyon17", stem, stem.split("_node")[0], f"C17-{r.center}", path,
                         path.stat().st_size if path.is_file() else None, sums.get(r.patient),
                         notes="" if path.is_file() else "file not on disk"))
    return rows


def cptac_rows(c: dict) -> list[dict]:
    sums = read_md5_file(c["checksums"])
    rows = []
    for path in sorted(Path(c["slide_dir"]).glob("*.svs")):
        case = cptac_case(path.name)
        # The site is the first two characters of the case ID. This is an
        # assumption about the CPTAC ID format: check it before you use the site.
        rows.append(_row("cptac_brca", path.stem, case, case[:2], path,
                         path.stat().st_size, sums.get(path.name)))
    return rows


def herohe_rows(c: dict) -> list[dict]:
    rows = []
    for release in map(Path, c["release_dirs"]):
        for mrxs in sorted(release.glob("*.mrxs"), key=lambda p: int(p.stem)):
            present, expected = mirax_completeness(mrxs)
            folder = mrxs.with_suffix("")
            size = mrxs.stat().st_size + (sum(f.stat().st_size for f in folder.iterdir()) if folder.is_dir() else 0)
            # A file in accepted_missing_files may be absent or empty: the slide stays, with a note.
            accepted = [Path(a).name for a in c.get("accepted_missing_files", [])
                        if Path(a).parts[:2] == (release.name, mrxs.stem)
                        and not ((folder / Path(a).name).is_file() and (folder / Path(a).name).stat().st_size > 0)]
            complete = expected is not None and present + len(accepted) == expected
            if not complete:
                notes = f"incomplete download: {present} of {expected or '?'} data folder files"
            elif accepted:
                notes = f"data file not available, accepted: {', '.join(accepted)}"
            else:
                notes = ""
            # The Training and Test folders reuse slide numbers, so the slide ID names the folder.
            slide_id = f"{release.name}_{mrxs.stem}"
            rows.append(_row("herohe", slide_id, slide_id, "HEROHE", mrxs, size, notes=notes))
    return rows


def bcnb_rows(c: dict) -> list[dict]:
    rows = []
    for path in sorted(Path(c["slide_dir"]).glob("*.jpg"), key=lambda p: int(p.stem)):
        notes = "" if path.with_suffix(".json").is_file() else "no tumor outline (.json)"
        rows.append(_row("bcnb", path.stem, path.stem, "BCNB", path, path.stat().st_size, notes=notes))
    return rows


def tiger_rows(c: dict) -> list[dict]:
    rows = []
    for subset, key in (("wsirois", "wsirois_dir"), ("wsibulk", "wsibulk_dir")):
        for path in sorted(Path(c[key]).glob("*.tif")):
            center = tiger_center(path.name)
            site = f"TCGA-{tcga_site(path.name)}" if center == "TCGA" else center
            rows.append(_row("tiger", path.stem, tiger_patient(path.name), site, path,
                             path.stat().st_size, subset=subset))
    return rows


def bcss_rows(c: dict, tcga: list[dict]) -> list[dict]:
    """One row for each BCSS mask, with its parent TCGA-BRCA slide."""
    by_key = {}
    for r in tcga:
        dx = re.search(r"-(DX\d+)\.", r["path"]).group(1)
        by_key[(r["patient_id"], dx)] = r
    rows = []
    for mask in sorted(Path(c["mask_dir"]).glob("*.png")):
        patient, dx = mask.name[:12], mask.name.split("_")[0].split("-")[-1]
        parent = by_key.get((patient, dx))
        if parent is None:
            rows.append(_row("bcss", mask.name.split("_")[0], patient, tcga_site(patient), "",
                             notes=f"parent slide not in the TCGA-BRCA manifest (mask {mask.name})"))
            continue
        row = dict(parent, cohort="bcss", notes=f"mask {mask.name}")
        rows.append(row)
    return rows


def mark_duplicate_files(rows: list[dict]) -> None:
    """Note each file that has the same md5 as another file of the cohort.
    The file with the shortest name (then the first by name) is kept; the notes
    of the others name it, and the exclusions table (`aim1.qc.exclusions`) excludes them."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("md5"):
            groups.setdefault(row["md5"], []).append(row)
    for same in groups.values():
        if len(same) < 2:
            continue
        kept = min(same, key=lambda r: (len(r["slide_id"]), r["slide_id"]))
        for row in same:
            if row is not kept:
                note = f"same file (md5) as {kept['slide_id']}; excluded"
                row["notes"] = "; ".join(n for n in (row["notes"], note) if n)


# --- Counts check ------------------------------------------------------------

def counts_check(m: dict[str, pd.DataFrame], cfg_cohorts: dict) -> pd.DataFrame:
    rows = []

    def add(cohort, check, expected, observed, note=""):
        ok = "" if expected is None else ("yes" if str(expected) == str(observed) else "NO")
        rows.append({"cohort": cohort, "check": check, "expected": expected,
                     "observed": observed, "match": ok, "note": note})

    if "tcga_brca" in m:
        t = m["tcga_brca"]
        add("tcga_brca", "slide files", 1133, len(t))
        add("tcga_brca", "cases", 1062, t["patient_id"].nunique())
        add("tcga_brca", "cases with 2 or more slides", 66, int((t.groupby("patient_id").size() > 1).sum()))
        add("tcga_brca", "tissue source sites", 39, t["site"].nunique())
        add("tcga_brca", "sites with 20 or more slides", 15, int((t.groupby("site").size() >= 20).sum()))
        add("tcga_brca", "slides without -DX in the name", 0, int((~t["slide_id"].str.contains("-DX")).sum()))
        partial = sorted(p.name for p in Path(cfg_cohorts["tcga_brca"]["slide_dir"]).glob("*.part.*"))
        add("tcga_brca", "leftover partial download files (*.part.*)", None, len(partial),
            "Not in the manifest. The complete slide of each one is on disk and in the manifest.")
    if "camelyon16" in m:
        ref = pd.read_csv(cfg_cohorts["camelyon16"]["labels"])
        add("camelyon16", "slides", 399, len(m["camelyon16"]))
        for cls, n in (("negative", 239), ("macro", 80), ("micro", 80)):
            add("camelyon16", f"reference.csv class {cls}", n, int((ref["class"] == cls).sum()))
        add("camelyon16", "centers (reference.csv column center)", 2, m["camelyon16"]["site"].nunique(),
            "The release gives centers 0 and 1; the release documentation names Radboud UMC and UMC Utrecht but no mapping.")
    if "camelyon17" in m:
        st = pd.read_csv(cfg_cohorts["camelyon17"]["labels"])
        st = st[st["patient"].str.endswith(".tif")]
        add("camelyon17", "labeled slides", 500, len(m["camelyon17"]))
        for cls, n in (("negative", 318), ("macro", 87), ("micro", 59), ("itc", 36)):
            add("camelyon17", f"stages.csv stage {cls}", n, int((st["stage"] == cls).sum()))
        contours = len(list((Path(cfg_cohorts["camelyon17"]["slide_dir"]).parent / "annotations").glob("*.xml")))
        add("camelyon17", "slides with contours", 50, contours)
        add("camelyon17", "centers", 5, m["camelyon17"]["site"].nunique())
    if "cptac_brca" in m:
        cp = m["cptac_brca"]
        add("cptac_brca", "local .svs files", 653, len(cp))
        tcia = ("The release (Version 1, 113.29 GB) has 653 files from 198 cases, as the Imaging Data "
                "Commons index of the same collection does (198 patients, 653 slides). The TCIA page counts "
                "do not count the released files.")
        add("cptac_brca", "images listed by TCIA", 642, len(cp), tcia)
        add("cptac_brca", "subjects listed by TCIA", 134, cp["patient_id"].nunique(),
            "Observed = distinct case IDs in the file names. " + tcia)
        add("cptac_brca", "files with an md5 in CPTAC-BRCA_v1.sums", 653, int(cp["md5"].notna().sum()))
        add("cptac_brca", "files identical to another file (same md5)", None,
            int(cp["notes"].fillna("").str.contains("same file (md5)", regex=False).sum()),
            "Each one is noted in the manifest and excluded.")
    if "herohe" in m:
        h = m["herohe"]
        complete = ~h["notes"].str.startswith("incomplete download")
        add("herohe", "Training slides (.mrxs)", 359, int(h["slide_id"].str.startswith("Training_").sum()),
            "Training (ground truth).xlsx lists 360 cases, and all 360 are on disk. 359 is from the paper.")
        add("herohe", "Test slides (.mrxs)", 150, int(h["slide_id"].str.startswith("Test_").sum()))
        add("herohe", "slides with a complete data folder", None, int(complete.sum()),
            "A slide whose data file is not available (accepted_missing_files) counts as complete.")
    if "bcnb" in m:
        add("bcnb", "slides", 1058, len(m["bcnb"]))
        outlines = sum(Path(p).with_suffix(".json").is_file() for p in m["bcnb"]["path"])
        add("bcnb", "slides with a tumor outline (.json)", 1058, outlines)
    if "tiger" in m:
        tg = m["tiger"]
        roi, bulk = tg[tg["subset"] == "wsirois"], tg[tg["subset"] == "wsibulk"]
        add("tiger", "WSIROIS slides (website)", 195, len(roi))
        add("tiger", "WSIROIS TCGA slides", 151, int(roi["site"].str.startswith("TCGA").sum()))
        add("tiger", "WSIROIS RUMC slides", 26, int((roi["site"] == "RUMC").sum()))
        add("tiger", "WSIROIS JB slides", 18, int((roi["site"] == "JB").sum()))
        add("tiger", "WSIBULK slides", 93, len(bulk))
        add("tiger", "WSIBULK RUMC slides", 57, int((bulk["site"] == "RUMC").sum()))
        add("tiger", "WSIBULK JB slides", 36, int((bulk["site"] == "JB").sum()))
        add("tiger", "WSIBULK patients", 93, bulk["patient_id"].nunique())
    if "bcss" in m:
        add("bcss", "masks", 151, len(m["bcss"]))
        add("bcss", "masks whose parent slide is in the TCGA-BRCA manifest", 151,
            int((m["bcss"]["path"] != "").sum()))
    for cohort, df in m.items():
        if cohort in ("bcss",):
            continue
        notes = df["notes"].fillna("")
        not_opened = notes.str.startswith(("incomplete download", "file not on disk"))
        if not_opened.any():
            add(cohort, "slides not opened (incomplete download)", None, int(not_opened.sum()))
        add(cohort, "slides without a pixel size", None, int((df["mpp_x"].isna() & ~not_opened).sum()))
        add(cohort, "slides that OpenSlide cannot open", None,
            int(notes.str.contains("OpenSlide cannot open").sum()))
    return pd.DataFrame(rows, dtype=object)


# --- Main --------------------------------------------------------------------

def _add_properties(rows: list[dict], workers: int = 16) -> None:
    def work(row):
        if not row["path"] or row["notes"].startswith(("incomplete download", "file not on disk")):
            return row
        props = read_slide_properties(row["path"])
        note = props.pop("notes")
        row.update(props)
        row["notes"] = "; ".join(n for n in (row["notes"], note) if n)
        return row
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, rows))


def build(cohorts: list[str]) -> dict[str, pd.DataFrame]:
    cfg = load_config()
    out_dir = cfg.output("manifests")
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cfg["cohorts"]

    builders = {
        "tcga_brca": tcga_rows, "camelyon16": camelyon16_rows, "camelyon17": camelyon17_rows,
        "cptac_brca": cptac_rows, "herohe": herohe_rows, "bcnb": bcnb_rows, "tiger": tiger_rows,
    }
    inputs = {
        "tcga_brca": [c["tcga_brca"]["download_manifest"]],
        "camelyon16": [c["camelyon16"]["labels"], c["camelyon16"]["checksums"]],
        "camelyon17": [c["camelyon17"]["labels"], c["camelyon17"]["checksums"]],
        "cptac_brca": [c["cptac_brca"]["checksums"]],
        "bcss": [c["tcga_brca"]["download_manifest"]],
    }
    rows: dict[str, list[dict]] = {}
    for cohort in cohorts:
        if cohort == "bcss":
            continue
        rows[cohort] = builders[cohort](c[cohort])
        _add_properties(rows[cohort])
        mark_duplicate_files(rows[cohort])
        print(f"{cohort}: {len(rows[cohort])} slides", flush=True)
    if "bcss" in cohorts:
        tcga = rows.get("tcga_brca")
        if tcga is None:
            tcga = pd.read_csv(out_dir / "tcga_brca.tsv", sep="\t", dtype=str).fillna("").to_dict("records")
        rows["bcss"] = bcss_rows(c["bcss"], tcga)
        print(f"bcss: {len(rows['bcss'])} masks", flush=True)

    frames = {}
    for cohort, cohort_rows in rows.items():
        path = out_dir / f"{cohort}.tsv"
        df = pd.DataFrame(cohort_rows, columns=COLUMNS)
        df.to_csv(path, sep="\t", index=False)
        write_provenance(path, inputs=inputs.get(cohort, []), config_path=cfg.path)
        frames[cohort] = df

    # The check covers every manifest on disk, not only the cohorts of this run.
    existing = {k: pd.read_csv(out_dir / f"{k}.tsv", sep="\t") for k in COHORTS if (out_dir / f"{k}.tsv").is_file()}
    for df in existing.values():
        df["notes"] = df["notes"].fillna("")
    check = counts_check(existing, c)
    check_path = out_dir / "counts_check.tsv"
    check.to_csv(check_path, sep="\t", index=False)
    write_provenance(check_path, inputs=[out_dir / f"{k}.tsv" for k in existing], config_path=cfg.path)
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohorts", nargs="*", help=f"any of {', '.join(COHORTS)} (default: all)")
    args = parser.parse_args(argv)
    unknown = set(args.cohorts) - set(COHORTS)
    if unknown:
        parser.error(f"unknown cohort: {', '.join(sorted(unknown))}")
    build(args.cohorts or list(COHORTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
