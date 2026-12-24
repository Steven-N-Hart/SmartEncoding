"""Build the label tables of each cohort.

Run from the root of the repository, after `source configs/env.sh`:

    uv run python -m aim1.labels.build_labels                # all cohorts
    uv run python -m aim1.labels.build_labels tcga camelyon  # some of them

For each group (`tcga`, `camelyon`, `cptac_brca`, `herohe`, `bcnb`) it reads the
label files of the configuration and the manifests, and writes two files to
`paths.outputs.labels`, each with a provenance file:

- `<group>_labels.parquet`: one row for each labeled patient (TCGA-BRCA,
  CPTAC-BRCA) or slide (CAMELYON, HEROHE, BCNB) in the manifest, one
  column for each task. TCGA-BRCA also has the sensitivity columns and
  the HRD score and leukocyte fraction themselves.
- `<group>_counts.tsv`: the count of each class before and after the
  restriction to the manifest.

It also sets the `has_label` column of the manifests of the group: "yes" for a
slide whose patient (or the slide itself) has at least one task label.
`build_manifest` leaves the column empty, so run this module again after it.

Each group has its own files.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from aim1.config import load_config
from aim1.data.build_manifest import tcga_patient
from aim1.labels import rules
from aim1.provenance import write_provenance

NA = pd.NA

# Data S1 (Thennavan et al. 2021) column names.
S1_HISTOLOGY = "2016 Histology Annotations"
S1_PAM50 = "PAM50 and Claudin-low (CLOW) Molecular Subtype"
S1_HER2 = "HER2.newly.derived"
MC3_COLUMNS = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "FILTER"]
HEROHE_RESULT = "Final Result (Ground truth)"

ID_COLUMNS = ("cohort", "slide_id", "patient_id", "source_id")
COLUMN_ORDER = (
    *ID_COLUMNS, "stratum", "F1", "F2", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11",
    "T1_tcga", "T4_ihc_fish", "T6_pass", "T7_pass", "T8_pass", "hrd_score", "leukocyte_fraction",
)
TASKS = ("F1", "F2", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11")


# --- Readers ----------------------------------------------------------------------

def read_thennavan(path) -> pd.DataFrame:
    return pd.read_excel(path, dtype=str)


def read_biotab(path) -> pd.DataFrame:
    """The Biotab patient file. Rows 2 and 3 repeat the header as CDE names and IDs."""
    return pd.read_csv(path, sep="\t", skiprows=[1, 2], dtype=str)


def read_mc3(path, patients: Iterable[str]) -> pd.DataFrame:
    """The MC3 calls of the given patients. The MAF covers all TCGA cancer types."""
    patients = set(patients)
    parts = [
        chunk[chunk["Tumor_Sample_Barcode"].str[:12].isin(patients)]
        for chunk in pd.read_csv(path, sep="\t", usecols=MC3_COLUMNS, dtype=str, chunksize=500_000)
    ]
    return pd.concat(parts, ignore_index=True)


def read_hrd(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")[["sampleID", "HRD"]]


def read_leukocyte(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, names=["cancer", "sample", "fraction"])[["sample", "fraction"]]


def read_tsv(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def read_lines(path) -> list[str]:
    return Path(path).read_text().split()


# --- Table ------------------------------------------------------------------------

def _primary_s1(s1: pd.DataFrame) -> pd.DataFrame:
    s1 = rules.primary_rows(s1, "CLID")
    s1 = s1.assign(patient_id=s1["CLID"].map(tcga_patient)).set_index("patient_id")
    if s1.index.duplicated().any():
        raise ValueError("Data S1 has more than one primary tumor for a patient")
    return s1


def tcga_patients(s1: pd.DataFrame, biotab: pd.DataFrame) -> list[str]:
    """The TCGA-BRCA patients: those in the Biotab file or with a primary tumor in Data S1."""
    return sorted(set(_primary_s1(s1).index) | set(biotab["bcr_patient_barcode"]))


def _ordered(table: pd.DataFrame) -> pd.DataFrame:
    return table[[c for c in COLUMN_ORDER if c in table.columns]]


def tcga_label_table(s1, biotab, maf, hrd, leukocyte, labels_cfg: dict) -> pd.DataFrame:
    """One row for each TCGA-BRCA patient, before the restriction to the manifest.
    T10 needs the restricted set, so `restrict_to_slides` adds it."""
    patients = tcga_patients(s1, biotab)
    s1 = _primary_s1(s1)
    bt = biotab.set_index("bcr_patient_barcode")

    def labels(values: pd.Series, rule, dtype="Int8") -> pd.Series:
        return values.map(rule).reindex(patients).astype(dtype)

    t = pd.DataFrame(index=pd.Index(patients, name="patient_id"))
    t["T1"] = labels(s1[S1_HISTOLOGY], rules.t1_histotype)
    t["T1_tcga"] = labels(bt["histological_type"], rules.t1_histotype_tcga)
    t["T2"] = labels(bt["er_status_by_ihc"], rules.ihc_status)
    t["T3"] = labels(bt["pr_status_by_ihc"], rules.ihc_status)
    t["T4"] = labels(s1[S1_HER2], rules.her2_status)
    t["T4_ihc_fish"] = pd.Series(
        [rules.t4_her2_ihc_fish(i, f) for i, f in zip(bt["her2_status_by_ihc"], bt["her2_fish_status"])],
        index=bt.index,
    ).reindex(patients).astype("Int8")
    t["T5"] = labels(s1[S1_PAM50], rules.t5_pam50, dtype="string")

    maf = maf[maf["Tumor_Sample_Barcode"].map(tcga_patient).isin(patients)]
    for task, gene in labels_cfg["mc3_genes"].items():
        for column, filters in ((task, labels_cfg["mc3_allowed_filters"]),
                                (f"{task}_pass", labels_cfg["mc3_sensitivity_filters"])):
            status = rules.mutation_status(maf, gene, filters, labels_cfg["mc3_silent_classes"])
            t[column] = status.reindex(patients).astype("Int8")

    hrd = rules.primary_rows(hrd, "sampleID")
    scores = hrd.set_index(hrd["sampleID"].map(tcga_patient))["HRD"]
    if scores.index.duplicated().any():
        raise ValueError("The HRD file has more than one primary tumor for a patient")
    scores = scores.reindex(patients).astype("Float64")
    t["hrd_score"] = scores
    t["T9"] = rules.hrd_high(scores, labels_cfg["hrd_threshold"])

    t["leukocyte_fraction"] = rules.leukocyte_by_patient(leukocyte).reindex(patients).astype("Float64")
    t["T11"] = labels(bt[labels_cfg["nodal_field"]], rules.nodal_status)
    return _ordered(t.reset_index().assign(cohort="tcga_brca"))


def restrict_to_slides(table: pd.DataFrame, slide_patients: Iterable[str]) -> pd.DataFrame:
    """Restriction to the manifest for TCGA-BRCA: keep the labeled patients with a
    slide in the manifest, then add T10, whose median is taken over these patients."""
    kept = table[table["patient_id"].isin(set(slide_patients))].reset_index(drop=True)
    kept["T10"] = rules.leukocyte_high(kept["leukocyte_fraction"])
    return _ordered(kept)


def restrict_to_manifest(table: pd.DataFrame, manifest: pd.DataFrame, on: str = "patient_id",
                         add: Iterable[str] = ()) -> pd.DataFrame:
    """Restriction to the manifest for the other cohorts: keep the rows whose `on`
    value is in the manifest, and add the manifest columns `add`."""
    keys = manifest[[on, *add]].drop_duplicates(on)
    return _ordered(table.merge(keys, on=on, how="inner"))


def camelyon_label_table(reference: pd.DataFrame, stages: pd.DataFrame) -> pd.DataFrame:
    """One row for each CAMELYON16 slide (`reference.csv`) and each labeled
    CAMELYON17 slide (`stages.csv`; the .zip rows are patients), with the slide
    stratum (negative, ITC, micro or macro), F1 and F2."""
    slides = stages[stages["patient"].str.endswith(".tif")]
    t = pd.concat([
        pd.DataFrame({"cohort": "camelyon16", "slide_id": reference["image"].str.removesuffix(".tif"),
                      "stratum": reference["class"]}),
        pd.DataFrame({"cohort": "camelyon17", "slide_id": slides["patient"].str.removesuffix(".tif"),
                      "stratum": slides["stage"]}),
    ], ignore_index=True)
    t["F1"] = t["stratum"].map(rules.f1_any_metastasis).astype("Int8")
    t["F2"] = t["stratum"].map(rules.f2_micro_or_itc).astype("Int8")
    return _ordered(t)


def _mapped(values: pd.Series, name_map: dict, rule) -> pd.Series:
    """Apply a TCGA-BRCA rule after the name map of an external cohort."""
    return values.map(lambda v: rule(name_map.get(v)) if isinstance(v, str) else NA).astype("Int8")


def cptac_label_table(patient, sample, mutations, sequenced: Iterable[str], labels_cfg: dict) -> pd.DataFrame:
    """CPTAC-BRCA from cBioPortal (brca_cptac_2020), with the TCGA-BRCA rules.
    The calls in `mutations` are the study's final calls, so no FILTER applies."""
    p = patient.set_index("patientId")
    ids = list(p.index)
    t = pd.DataFrame({"cohort": "cptac_brca", "patient_id": [rules.cptac_case_id(i) for i in ids],
                      "source_id": ids})
    t["T2"] = _mapped(p["ER_UPDATED_CLINICAL_STATUS"], rules.CPTAC_STATUS, rules.ihc_status).values
    t["T3"] = _mapped(p["PR_CLINICAL_STATUS"], rules.CPTAC_STATUS, rules.ihc_status).values
    t["T4"] = _mapped(p["ERBB2_UPDATED_CLINICAL_STATUS"], rules.CPTAC_STATUS, rules.her2_status).values
    pam50 = sample.set_index("sampleId")["PAM50"].map(rules.CPTAC_PAM50).map(rules.t5_pam50)
    t["T5"] = pam50.reindex(ids).astype("string").values
    for task, gene in labels_cfg["mc3_genes"].items():
        status = rules.gene_mutated(mutations["patientId"], mutations["hugoGeneSymbol"], mutations["mutationType"],
                                    sequenced, gene, labels_cfg["mc3_silent_classes"])
        t[task] = status.reindex(ids).astype("Int8").values
    return _ordered(t)


def herohe_label_table(training: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """HEROHE, from the ground-truth files of the Training and Test folders.
    The folders reuse case numbers, so the ID names the folder, as in the manifest."""
    parts = [
        pd.DataFrame({"cohort": "herohe", "patient_id": [f"{folder}_{c}" for c in truth["Case"]],
                      "source_id": truth["Case"].astype(str),
                      "T4": truth[HEROHE_RESULT].map(rules.her2_status).astype("Int8")})
        for folder, truth in (("Training", training), ("Test", test))
    ]
    return _ordered(pd.concat(parts, ignore_index=True))


def bcnb_label_table(clinical: pd.DataFrame) -> pd.DataFrame:
    """BCNB, from `patient-clinical-data.xlsx`. One slide for each patient."""
    def labels(column, rule):
        return clinical[column].map(rule).astype("Int8")

    t = pd.DataFrame({"cohort": "bcnb", "patient_id": clinical["Patient ID"].astype(str)})
    t["T1"] = labels("Tumour Type", rules.t1_histotype)
    t["T2"] = labels("ER", rules.ihc_status)
    t["T3"] = labels("PR", rules.ihc_status)
    t["T4"] = labels("HER2", rules.her2_status)
    t["T11"] = _mapped(clinical["ALN status"], rules.BCNB_ALN, rules.nodal_status)
    return _ordered(t)


def _class_counts(series: pd.Series) -> dict[str, int]:
    if pd.api.types.is_float_dtype(series):
        return {"with a value": int(series.notna().sum()), "NA": int(series.isna().sum())}
    counts = {str(k): int(v) for k, v in series.dropna().value_counts().sort_index().items()}
    counts["NA"] = int(series.isna().sum())
    return counts


def label_counts(before: pd.DataFrame, after: pd.DataFrame, cohort: str, unit: str) -> pd.DataFrame:
    """The count of each class of each column, before and after the restriction to
    the manifest. `unit` names the rows: patients or slides."""
    rows = [{"cohort": cohort, "column": "rows", "value": unit,
             "before_restriction": len(before), "after_restriction": len(after)}]
    for name in [c for c in COLUMN_ORDER if c not in ID_COLUMNS and (c in before or c in after)]:
        # A column that a table does not have (T10 before the restriction) gives no count; a class it does not have gives 0.
        b = _class_counts(before[name]) if name in before else None
        a = _class_counts(after[name]) if name in after else None
        for value in dict.fromkeys([*(b or {}), *(a or {})]):
            rows.append({"cohort": cohort, "column": name, "value": value,
                         "before_restriction": None if b is None else b.get(value, 0),
                         "after_restriction": None if a is None else a.get(value, 0)})
    return pd.DataFrame(rows, dtype=object)


def labeled(table: pd.DataFrame, on: str) -> set[str]:
    """The `on` values of the rows that have at least one task label."""
    tasks = [c for c in TASKS if c in table]
    return set(table.loc[table[tasks].notna().any(axis=1), on])


def mark_manifest(manifest: pd.DataFrame, labeled_ids: set[str], on: str) -> pd.DataFrame:
    return manifest.assign(has_label=manifest[on].isin(labeled_ids).map({True: "yes", False: "no"}))


# --- Main -------------------------------------------------------------------------

def _check_rules(labels_cfg: dict) -> None:
    """Stop if the configuration asks for a rule that this code does not apply."""
    expected = {"leukocyte_median_set": "patients_with_slide", "leukocyte_aliquot_rule": "mean"}
    for key, value in expected.items():
        if labels_cfg.get(key) != value:
            raise ValueError(f"labels.{key} is {labels_cfg.get(key)!r}; this code applies {value!r} only")


def _manifest(cfg, cohort: str) -> tuple[pd.DataFrame, Path]:
    """The manifest as text, so that writing it again changes only `has_label`."""
    path = cfg.output("manifests") / f"{cohort}.tsv"
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False), path


def _tcga(cfg):
    files = cfg["cohorts"]["tcga_brca"]["label_files"]
    s1 = read_thennavan(files["thennavan_s1"])
    biotab = read_biotab(files["biotab_patient"])
    maf = read_mc3(files["mc3_maf"], tcga_patients(s1, biotab))
    before = tcga_label_table(s1, biotab, maf, read_hrd(files["hrd"]), read_leukocyte(files["leukocyte"]),
                              cfg["labels"])
    manifest, manifest_path = _manifest(cfg, "tcga_brca")
    return before, restrict_to_slides(before, manifest["patient_id"]), [*files.values(), manifest_path], "patients"


def _camelyon(cfg):
    c = cfg["cohorts"]
    before = camelyon_label_table(pd.read_csv(c["camelyon16"]["labels"]), pd.read_csv(c["camelyon17"]["labels"]))
    (m16, p16), (m17, p17) = _manifest(cfg, "camelyon16"), _manifest(cfg, "camelyon17")
    after = restrict_to_manifest(before, pd.concat([m16, m17]), on="slide_id", add=("patient_id",))
    return before, after, [c["camelyon16"]["labels"], c["camelyon17"]["labels"], p16, p17], "slides"


def _cptac(cfg):
    files = cfg["cohorts"]["cptac_brca"]["label_files"]
    before = cptac_label_table(read_tsv(files["patient"]), read_tsv(files["sample"]), read_tsv(files["mutations"]),
                               read_lines(files["sequenced"]), cfg["labels"])
    manifest, manifest_path = _manifest(cfg, "cptac_brca")
    return before, restrict_to_manifest(before, manifest), [*files.values(), manifest_path], "patients"


def _herohe(cfg):
    files = cfg["cohorts"]["herohe"]["label_files"]
    before = herohe_label_table(pd.read_excel(files["Training"]), pd.read_excel(files["Test"]))
    manifest, manifest_path = _manifest(cfg, "herohe")
    return before, restrict_to_manifest(before, manifest), [*files.values(), manifest_path], "slides"


def _bcnb(cfg):
    path = cfg["cohorts"]["bcnb"]["label_files"]["clinical"]
    before = bcnb_label_table(pd.read_excel(path))
    manifest, manifest_path = _manifest(cfg, "bcnb")
    return before, restrict_to_manifest(before, manifest), [path, manifest_path], "slides"


GROUPS = {"tcga": _tcga, "camelyon": _camelyon, "cptac_brca": _cptac, "herohe": _herohe, "bcnb": _bcnb}
# The manifests of each group, and the column that joins them to the label table.
MANIFESTS = {"tcga": (("tcga_brca",), "patient_id"), "camelyon": (("camelyon16", "camelyon17"), "slide_id"),
             "cptac_brca": (("cptac_brca",), "patient_id"), "herohe": (("herohe",), "patient_id"),
             "bcnb": (("bcnb",), "patient_id")}


def build(groups: Iterable[str]) -> dict[str, pd.DataFrame]:
    cfg = load_config()
    _check_rules(cfg["labels"])
    out_dir = cfg.output("labels")
    paths = {g: (out_dir / f"{g}_labels.parquet", out_dir / f"{g}_counts.tsv") for g in groups}
    manifests = [cfg.output("manifests") / f"{c}.tsv" for g in groups for c in MANIFESTS[g][0]]
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {}
    for group, (table_path, counts_path) in paths.items():
        before, after, inputs, unit = GROUPS[group](cfg)
        counts = pd.concat([label_counts(before[before["cohort"] == c], after[after["cohort"] == c], c, unit)
                            for c in before["cohort"].unique()], ignore_index=True)
        after.to_parquet(table_path, index=False)
        counts.to_csv(counts_path, sep="\t", index=False)
        for path in (table_path, counts_path):
            write_provenance(path, inputs=inputs, config_path=cfg.path)
        cohorts, on = MANIFESTS[group]
        ids = labeled(after, on)
        for cohort in cohorts:
            manifest, manifest_path = _manifest(cfg, cohort)
            mark_manifest(manifest, ids, on).to_csv(manifest_path, sep="\t", index=False)
            write_provenance(manifest_path, inputs=[table_path], config_path=cfg.path, append=True)
        print(f"{group}: {len(before)} {unit} in the label files, {len(after)} in the manifest", flush=True)
        tables[group] = after
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="*", help=f"any of {', '.join(GROUPS)} (default: all)")
    args = parser.parse_args(argv)
    unknown = set(args.groups) - set(GROUPS)
    if unknown:
        parser.error(f"unknown group: {', '.join(sorted(unknown))}")
    build(args.groups or list(GROUPS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
