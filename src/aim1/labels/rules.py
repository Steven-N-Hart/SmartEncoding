"""The label rules of Supplementary Table 12, one function for each rule.

Each scalar rule returns 1 (positive), 0 (negative) or pd.NA (excluded). The
values that a rule reads are the words of its source file, listed here as the
name map of each task. The study constants (the HRD threshold, the MC3
filters and silent classes, the genes) come from `configs/aim1.yaml` (`labels`).
"""
from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from aim1.data.build_manifest import tcga_patient

NA = pd.NA

# Name maps. Source word -> label.
T1_REREVIEW = {"Invasive ductal carcinoma": 0, "Invasive lobular carcinoma": 1}      # Data S1
T1_TCGA = {"Infiltrating Ductal Carcinoma": 0, "Infiltrating Lobular Carcinoma": 1}  # Biotab histological_type
STATUS = {"Positive": 1, "Negative": 0}                                              # Biotab IHC and FISH; Data S1 HER2
T5_CLASSES = ("LumA", "LumB", "Basal", "HER2E")                                      # Data S1; normal-like, CLOW excluded
F1_STAGES = {"negative": 0, "itc": 1, "micro": 1, "macro": 1}                        # reference.csv class, stages.csv stage
F2_STAGES = {"negative": 0, "itc": 1, "micro": 1}                                    # macro excluded

# External cohorts: source word -> TCGA-BRCA word, so that the TCGA-BRCA rule applies.
CPTAC_STATUS = {"Positive": "Positive", "positive": "Positive",                       # cBioPortal ER, PR, ERBB2
                "Negative": "Negative", "negative": "Negative", "equivocal": "Equivocal"}
CPTAC_PAM50 = {"LumA": "LumA", "LumB": "LumB", "Basal": "Basal", "Her2": "HER2E",     # cBioPortal PAM50
               "Normal-like": "normal-like"}
BCNB_ALN = {"N0": "N0", "N+(1-2)": "N1", "N+(>2)": "N1"}                              # ALN status: N+ against N0


def _lookup(mapping: dict, value):
    return mapping.get(value.strip(), NA) if isinstance(value, str) else NA


# --- Primary tumors ----------------------------------------------------------

def is_primary_tumor(sample_barcode: str) -> bool:
    """Sample type 01: characters 14 and 15 of a TCGA sample barcode."""
    return sample_barcode[13:15] == "01"


def primary_rows(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """The rows whose sample barcode in `column` is a primary tumor."""
    return frame[frame[column].map(is_primary_tumor).astype(bool)]


# --- Scalar rules -----------------------------------------------------------------

def t1_histotype(annotation):
    """T1: re-reviewed histotype (Data S1), lobular 1 against ductal 0."""
    return _lookup(T1_REREVIEW, annotation)


def t1_histotype_tcga(histological_type):
    """T1 sensitivity: the TCGA `histological_type` field."""
    return _lookup(T1_TCGA, histological_type)


def ihc_status(value):
    """T2, T3: ER or PR by IHC. "Not Evaluated" and "Indeterminate" are excluded."""
    return _lookup(STATUS, value)


def her2_status(value):
    """T4: the HER2 status. TCGA-BRCA: `HER2.newly.derived` (Data S1), where
    "Indeterminate" and "CopyNum Not Available" are excluded. External cohorts:
    the final status of the cohort."""
    return _lookup(STATUS, value)


def t4_her2_ihc_fish(ihc, fish):
    """T4 sensitivity: positive if IHC or FISH is positive; else negative if
    IHC or FISH is negative; else excluded (for example IHC equivocal without FISH)."""
    results = [STATUS.get(v.strip()) if isinstance(v, str) else None for v in (ihc, fish)]
    if 1 in results:
        return 1
    if 0 in results:
        return 0
    return NA


def t5_pam50(value):
    """T5: the four PAM50 classes of Data S1."""
    value = value.strip() if isinstance(value, str) else value
    return value if value in T5_CLASSES else NA


def nodal_status(value):
    """T11: pathologic N1 to N3 (1) against N0 (0), with N0 (i+) and N1mi by their
    N category. NX and missing values are excluded."""
    if not isinstance(value, str):
        return NA
    value = value.strip()
    if value.startswith("N0"):
        return 0
    if value[:2] in ("N1", "N2", "N3"):
        return 1
    return NA


def f1_any_metastasis(stage):
    """F1: any metastasis (macro, micro or ITC) against negative."""
    return _lookup(F1_STAGES, stage)


def f2_micro_or_itc(stage):
    """F2: micrometastasis or ITC against negative. Macrometastasis is excluded."""
    return _lookup(F2_STAGES, stage)


def cptac_case_id(cbioportal_id: str) -> str:
    """The slide case ID of a cBioPortal CPTAC-BRCA patient: X01BR001 -> 01BR001.
    The two CPT IDs (CPT000814, CPT001846) match no slide file and stay as they are."""
    return cbioportal_id[1:] if cbioportal_id.startswith("X") else cbioportal_id


# --- Table rules ------------------------------------------------------------------

def mc3_filter_allowed(filter_value: str, allowed: Iterable[str]) -> bool:
    """True if every flag of an MC3 `FILTER` value is allowed. MC3 separates flags with commas."""
    return set(filter_value.split(",")) <= set(allowed)


def gene_mutated(patients: pd.Series, genes: pd.Series, classes: pd.Series, exome: Iterable[str],
                 gene: str, silent_classes: Iterable[str]) -> pd.Series:
    """T6 to T8: 1 if a patient with exome data has a call in `gene` whose class
    is not silent, else 0. The three series give the patient, gene and class of each call."""
    hit = (genes == gene) & ~classes.isin(list(silent_classes))
    mutated = set(patients[hit])
    exome = sorted(set(exome))
    return pd.Series([int(p in mutated) for p in exome], index=exome, dtype="Int8")


def mutation_status(maf: pd.DataFrame, gene: str, allowed_filters: Iterable[str],
                    silent_classes: Iterable[str]) -> pd.Series:
    """T6 to T8 from MC3: a non-silent call with an allowed `FILTER` in the
    primary tumor. Only patients with primary-tumor exome data (any MC3 call in
    a sample of type 01) get a label."""
    primary = primary_rows(maf, "Tumor_Sample_Barcode")
    patients = primary["Tumor_Sample_Barcode"].map(tcga_patient)
    allowed = primary["FILTER"].map(lambda f: mc3_filter_allowed(f, allowed_filters)).astype(bool)
    return gene_mutated(patients[allowed], primary["Hugo_Symbol"][allowed],
                        primary["Variant_Classification"][allowed], patients, gene, silent_classes)


def hrd_high(scores: pd.Series, threshold: float) -> pd.Series:
    """T9: 1 if the HRD score is at or above the threshold."""
    return (scores >= threshold).astype("Int8")


def leukocyte_by_patient(estimates: pd.DataFrame) -> pd.Series:
    """The leukocyte fraction of each patient: the mean over the primary-tumor
    aliquots (`labels.leukocyte_aliquot_rule`). Columns: sample, fraction."""
    primary = primary_rows(estimates, "sample")
    return primary.groupby(primary["sample"].map(tcga_patient))["fraction"].mean().rename_axis(None)


def leukocyte_high(fractions: pd.Series) -> pd.Series:
    """T10: 1 if the fraction is above the median of the given patients. Pass
    the patients of the manifest. A missing fraction is excluded and not in the median."""
    fractions = fractions.astype("Float64")
    return (fractions > fractions.median()).astype("Int8")
