"""Mirror a public Google Drive folder tree, file by file, in parallel.

Usage: python gdrive_mirror.py FOLDER_URL DEST [--workers N] [--skip REGEX]
Writes DEST/_listing.tsv (drive id, relative path). Files that already exist with
non-zero size are skipped, so reruns resume; Drive quota errors are retried with backoff.
Files are fetched shallowest path first.
gdown is used only to list the folder; files are fetched directly from drive.usercontent.google.com.
"""
import argparse, html, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import gdown, requests

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("dest")
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--skip")
a = ap.parse_args(); os.makedirs(a.dest, exist_ok=True)

files = gdown.download_folder(a.url, output=a.dest, skip_download=True, quiet=True)
with open(os.path.join(a.dest, "_listing.tsv"), "w") as f:
    f.write("".join(f"{x.id}\t{x.path}\n" for x in files))
skip = re.compile(a.skip) if a.skip else None
todo = [x for x in files if not (skip and skip.search(x.path))
        and not (os.path.exists(os.path.join(a.dest, x.path)) and os.path.getsize(os.path.join(a.dest, x.path)) > 0)]
# Shallowest paths first, so small top-level files (MIRAX .mrxs, ground-truth xlsx) come before the bulk data.
todo.sort(key=lambda x: x.path.count("/"))
print(f"{len(files)} listed, {len(todo)} to fetch", flush=True)

URL = "https://drive.usercontent.google.com/download"

def fetch(file_id, out):
    with requests.Session() as s:
        r = s.get(URL, params={"id": file_id, "export": "download", "confirm": "t"}, stream=True, timeout=120)
        if r.headers.get("Content-Type", "").startswith("text/html"):
            # Virus-scan warning page for large files: resubmit its hidden form fields.
            page = r.text
            fields = dict(re.findall(r'name="([^"]+)" value="([^"]*)"', page))
            if "uuid" not in fields:
                raise IOError("HTML instead of file: " + re.sub(r"<[^>]+>|\s+", " ", html.unescape(page))[:150])
            r = s.get(URL, params=fields, stream=True, timeout=120)
            if r.headers.get("Content-Type", "").startswith("text/html"):
                raise IOError("HTML after confirm (quota?)")
        r.raise_for_status()
        with open(out + ".part", "wb") as f:
            for b in r.iter_content(8 << 20): f.write(b)
    os.replace(out + ".part", out)

def get(x):
    out = os.path.join(a.dest, x.path); os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(10):
        try:
            fetch(x.id, out)
            if os.path.getsize(out) > 0:
                return x.path
        except Exception as e:
            print(f"retry {x.path} ({type(e).__name__}: {str(e)[:120]})", flush=True)
        time.sleep(min(600, 30 * 2 ** attempt))
    raise IOError("gave up on " + x.path)

fails = 0
with ThreadPoolExecutor(a.workers) as ex:
    futs = [ex.submit(get, x) for x in todo]
    for i, f in enumerate(as_completed(futs), 1):
        try: print(f"[{i}/{len(todo)}] {f.result()}", flush=True)
        except Exception as e: fails += 1; print("FAIL", e, flush=True)
print(f"done, {fails} failures"); sys.exit(1 if fails else 0)
