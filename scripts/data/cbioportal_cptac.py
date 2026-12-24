"""Fetch cBioPortal study brca_cptac_2020 (clinical + mutations) via the public API.

Usage: python cbioportal_cptac.py DEST
Writes DEST/clinical_sample.tsv, DEST/clinical_patient.tsv, DEST/mutations.tsv.
"""
import csv, json, os, sys, urllib.request
API, ST = "https://www.cbioportal.org/api", "brca_cptac_2020"
dest = sys.argv[1]; os.makedirs(dest, exist_ok=True)

def call(path, body=None):
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json", "Accept": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))

def wide(rows, key):
    out = {}
    for r in rows: out.setdefault(r[key], {key: r[key]})[r["clinicalAttributeId"]] = r["value"]
    return list(out.values())

def write(name, rows):
    cols = sorted({k for r in rows for k in r}, key=lambda c: (c not in ("patientId", "sampleId"), c))
    with open(os.path.join(dest, name), "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(name, len(rows), "rows")

write("clinical_sample.tsv", wide(call(f"/studies/{ST}/clinical-data?clinicalDataType=SAMPLE&projection=DETAILED"), "sampleId"))
write("clinical_patient.tsv", wide(call(f"/studies/{ST}/clinical-data?clinicalDataType=PATIENT&projection=DETAILED"), "patientId"))
muts = call(f"/molecular-profiles/{ST}_mutations/mutations/fetch?projection=DETAILED", {"sampleListId": f"{ST}_all"})
for m in muts: m["hugoGeneSymbol"] = m.get("gene", {}).get("hugoGeneSymbol"); m.pop("gene", None)
write("mutations.tsv", muts)
samples = call(f"/sample-lists/{ST}_sequenced/sample-ids")
open(os.path.join(dest, "sequenced_samples.txt"), "w").write("\n".join(samples) + "\n"); print("sequenced", len(samples))
