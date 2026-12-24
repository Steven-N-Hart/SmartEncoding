"""Download all TCGA-BRCA diagnostic slides (open access).

The file list comes from the GDC API; the bytes come from GDC's AWS Open Data mirror
(s3://tcga-2-open/<file_id>/<file_name>), which is far faster than the GDC /data endpoint.

Usage: python gdc_download.py DEST [--workers N]
Writes DEST/manifest.tsv (file_id, file_name, md5, size, case) and DEST/<file_name>.
Each file is md5-checked; finished files are skipped on rerun.
"""
import argparse, hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.config import Config

ap = argparse.ArgumentParser(); ap.add_argument("dest"); ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args(); os.makedirs(a.dest, exist_ok=True)
API = "https://api.gdc.cancer.gov"
filt = {"op": "and", "content": [
    {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-BRCA"]}},
    {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
    {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}}]}
q = {"filters": filt, "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id", "size": 5000, "format": "json"}
req = urllib.request.Request(API + "/files", json.dumps(q).encode(), {"Content-Type": "application/json"})
hits = json.load(urllib.request.urlopen(req))["data"]["hits"]
with open(os.path.join(a.dest, "manifest.tsv"), "w") as f:
    f.write("file_id\tfile_name\tmd5\tsize\tcase\n")
    for h in sorted(hits, key=lambda h: h["file_name"]):
        f.write(f'{h["file_id"]}\t{h["file_name"]}\t{h["md5sum"]}\t{h["file_size"]}\t{h["cases"][0]["submitter_id"]}\n')

s3 = boto3.client("s3", region_name="us-east-1",
                  config=Config(signature_version=UNSIGNED, max_pool_connections=64, retries={"max_attempts": 10}))
tc = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)

def md5(p):
    m = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""): m.update(b)
    return m.hexdigest()

def get(h):
    out = os.path.join(a.dest, h["file_name"])
    if os.path.exists(out) and os.path.getsize(out) == h["file_size"]:
        return h["file_name"] + " (exists)"
    part = out + ".part"
    for attempt in range(8):
        try:
            s3.download_file("tcga-2-open", f'{h["file_id"]}/{h["file_name"]}', part, Config=tc)
            if os.path.getsize(part) == h["file_size"] and md5(part) == h["md5sum"]:
                os.replace(part, out); return h["file_name"]
            os.remove(part); print(f"checksum mismatch {h['file_name']}", flush=True)
        except Exception as e:
            print(f"retry {h['file_name']} ({e})", flush=True); time.sleep(10 * (attempt + 1))
    raise IOError("gave up on " + h["file_name"])

print(f"{len(hits)} files, {sum(h['file_size'] for h in hits)/1e12:.2f} TB", flush=True)
fails = 0
with ThreadPoolExecutor(a.workers) as ex:
    futs = [ex.submit(get, h) for h in hits]
    for i, f in enumerate(as_completed(futs), 1):
        try: print(f"[{i}/{len(hits)}] {f.result()}", flush=True)
        except Exception as e: fails += 1; print("FAIL", e, flush=True)
print(f"done, {fails} failures"); sys.exit(1 if fails else 0)
