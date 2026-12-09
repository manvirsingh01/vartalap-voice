#!/usr/bin/env bash
# Re-run the REA model-artifact inspection for VoxCPM1.5 and VoxCPM2 and rebuild the summaries.
# Everything stays inside this folder; the VoxCPM1.5 weights are read (never modified) from the app.
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$PWD/.tools/node/bin:$PATH"   # REA needs Node >= 24.22.1; portable copy lives here
REA="node $PWD/rea/scripts/rea.mjs"         # REA built from the cloned main branch (reads PyTorch ZIPs)
V15="${V15_DIR:-$PWD/../same_same_but_diffrent/models/openbmb__VoxCPM1.5}"
V2="$PWD/weights/voxcpm2"

mkdir -p evidence/voxcpm1.5 evidence/voxcpm2

inspect() {  # inspect <file> <out.json>
  rm -f "$2"
  $REA inspect-model-artifact "$1" --detail complete --json > "$2"
  echo "REA: $(basename "$1") -> $2"
}

inspect "$V15/model.safetensors"               evidence/voxcpm1.5/model.safetensors.rea.json
inspect "$V15/audiovae.pth"                    evidence/voxcpm1.5/audiovae.pth.rea.json
inspect "$V2/model.safetensors.header-only"    evidence/voxcpm2/model.safetensors.rea.json
inspect "$V2/audiovae.pth"                     evidence/voxcpm2/audiovae.pth.rea.json

for v in voxcpm1.5 voxcpm2; do
  python3 tools/summarize_rea.py evidence/$v/model.safetensors.rea.json evidence/$v/audiovae.pth.rea.json \
    > evidence/$v/summary.md
done
echo "Summaries: evidence/voxcpm1.5/summary.md, evidence/voxcpm2/summary.md"
