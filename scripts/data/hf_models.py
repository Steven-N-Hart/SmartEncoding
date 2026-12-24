"""Download the Hugging Face model weights of the study into the cache at HF_HOME.

Usage: HF_HOME=$D/cache/huggingface python scripts/data/hf_models.py [REPO ...]
HF_TOKEN must give access to the gated repos. A repo that the token cannot read is reported
and skipped, so run the script again after access is granted. Finished files are not fetched again.
"""
import os, sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

REPOS = [
    "MahmoodLab/UNI2-h",
    "paige-ai/Virchow2",
    "MahmoodLab/conchv1_5",
    "prov-gigapath/prov-gigapath",
    "prov-gigapath/prov-gigapath-flash",  # GigaPath-Flash
    "Zipper-1/CARE",
    "MahmoodLab/hest-tissue-seg",          # Trident's HEST segmenter and GrandQC models
]

home = os.environ.get("HF_HOME", "")
if not home:
    sys.exit("Set HF_HOME to the cache directory.")
api = HfApi()
missing = []
for repo in sys.argv[1:] or REPOS:
    try:
        api.auth_check(repo)
    except (GatedRepoError, RepositoryNotFoundError):
        print(f"NO ACCESS {repo}: request it at https://huggingface.co/{repo}", flush=True)
        missing.append(repo)
        continue
    path = snapshot_download(repo)
    print(f"done {repo} -> {path}", flush=True)
print(f"finished, {len(missing)} without access: {' '.join(missing) or '-'}", flush=True)
sys.exit(1 if missing else 0)
