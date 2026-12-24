#!/bin/bash
# Download the CPTAC-BRCA slides from the public Faspex package of The Cancer Imaging Archive
# (Aspera; needs `ascli` from the aspera-cli Ruby gem on PATH), then check their md5 sums.
# Usage: tcia_cptac_brca.sh DEST
set -euo pipefail
dest=$1
link=$(curl -sL https://www.cancerimagingarchive.net/collection/cptac-brca/ |
  grep -o -E 'https://faspex\.cancerimagingarchive\.net/aspera/faspex/public/package\?context=[A-Za-z0-9=]+' | head -n 1)
mkdir -p "$dest"; echo "$link" > "$dest/_faspex_link.txt"
ascli faspex5 packages receive --url="$link" --to-folder="$dest" --ts=@json:'{"resume_policy":"sparse_csum"}'
cd "$dest/PKG - CPTAC-BRCA_v1" && md5sum --quiet -c CPTAC-BRCA_v1.sums && echo "all md5 OK"
