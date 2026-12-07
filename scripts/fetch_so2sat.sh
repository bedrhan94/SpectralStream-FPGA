#!/usr/bin/env bash
# Download So2Sat LCZ42 v4 (official HuggingFace mirror named in https://github.com/zhu-xlab/So2Sat-LCZ42, CC BY 4.0)
# with resume, and verify every file against the LFS sha256 of the 2026-11-29 file listing
# (V3/08_Datasets/so2sat_hf_tree_20261129.json). validation.h5.gz is NOT downloaded: its cities are the test cities.
#   fetch_so2sat.sh
set -euo pipefail
D="$SATX_V3_ROOT/08_Datasets/So2Sat_LCZ42/raw"
mkdir -p "$D"
BASE=https://huggingface.co/datasets/zhu-xlab/So2Sat-LCZ42/resolve/main/v4
declare -A SHA=(
  [testing_geo.h5]=c7b7710046b849ab76132c510d22be7f2154b898e974fe55744fc55a4490274e
  [training_geo.h5]=9421a772ff51dce2fba1a48b3de20b47c070f6ba5eabd5c0a68439995cd30618
  [validation_geo.h5]=e701f5fa2ead54353c08451deda82b7546a6e9e92d2bc171c7c71affb4d9db08
  [testing.h5.gz]=df7c3498bd265d21dbec03f5f618b0a901848536f96f0ff4f4e80be782d17f97
  [training.h5.gz]=a72f8e834198312360c217b23fc3b9e1af3acd916b046d9bd0f91fa93d402b27)
for f in README.md read_file.py testing_geo.h5 training_geo.h5 validation_geo.h5 testing.h5.gz training.h5.gz; do
  echo "$(date -u +%FT%TZ) fetch $f"
  curl -fL --retry 10 --retry-delay 30 -C - -sS -o "$D/$f" "$BASE/$f" || curl -fL --retry 10 -sS -o "$D/$f" "$BASE/$f"
  if [[ -n ${SHA[$f]:-} ]]; then
    got=$(sha256sum "$D/$f" | cut -d" " -f1)
    [[ $got == "${SHA[$f]}" ]] || { echo "SHA256 MISMATCH $f: $got"; exit 1; }
    echo "  sha256 ok $f"
  fi
done
sha256sum "$D"/* > "$D/SHA256SUMS"
chmod a-w "$D"/*
echo "$(date -u +%FT%TZ) done"
