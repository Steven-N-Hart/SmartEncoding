"""Mirror public S3 prefixes (unsigned) into a local directory.

Usage: python s3_sync.py BUCKET DEST PREFIX [PREFIX ...] [--regex PATTERN] [--workers N]
Files whose local size already matches are skipped; downloads go to *.part first.
"""
import argparse, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
from boto3.s3.transfer import TransferConfig
from botocore import UNSIGNED
from botocore.config import Config

ap = argparse.ArgumentParser()
ap.add_argument("bucket"); ap.add_argument("dest"); ap.add_argument("prefixes", nargs="+")
ap.add_argument("--regex"); ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
s3 = boto3.client("s3", region_name="us-west-2",
                  config=Config(signature_version=UNSIGNED, max_pool_connections=64, retries={"max_attempts": 10}))
tc = TransferConfig(multipart_chunksize=64 << 20, max_concurrency=8)
pat = re.compile(a.regex) if a.regex else None

todo = []
for p in a.prefixes:
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=a.bucket, Prefix=p):
        for o in page.get("Contents", []):
            k = o["Key"]
            if k.endswith("/") or (pat and not pat.search(k)):
                continue
            out = os.path.join(a.dest, k)
            if os.path.exists(out) and os.path.getsize(out) == o["Size"]:
                continue
            todo.append((k, o["Size"], out))
print(f"{len(todo)} files, {sum(t[1] for t in todo)/1e9:.1f} GB to fetch", flush=True)

def get(k, size, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    s3.download_file(a.bucket, k, out + ".part", Config=tc)
    if os.path.getsize(out + ".part") != size:
        raise IOError(f"size mismatch {k}")
    os.replace(out + ".part", out)
    return k

fails = 0
with ThreadPoolExecutor(a.workers) as ex:
    futs = {ex.submit(get, *t): t[0] for t in todo}
    for i, f in enumerate(as_completed(futs), 1):
        try:
            print(f"[{i}/{len(todo)}] {f.result()}", flush=True)
        except Exception as e:
            fails += 1; print(f"FAIL {futs[f]}: {e}", flush=True)
print(f"done, {fails} failures"); sys.exit(1 if fails else 0)
