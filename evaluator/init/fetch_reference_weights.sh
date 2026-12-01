#!/usr/bin/env bash
# Reference-only models (each exceeds the 200 MB on-device budget, so they are not stored
# in the weights source). Used only by the reference / sweep benchmarks. Idempotent.
set -euo pipefail
DST="${HOME}/lighthq-ref-weights"
mkdir -p "$DST/trackers" "$DST/refiners"
fetch() {  # url dest sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet - 2>/dev/null; then return 0; fi
  for i in 1 2 3; do
    curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2" && break || sleep 10
  done
  echo "$3  $2" | sha256sum -c --quiet -
}
fetch "https://drive.usercontent.google.com/download?id=1KTJdR354BtFEGTrA_a4fcKUUHe2woxtn&export=download&confirm=t" \
  "$DST/trackers/SwinB_DeAOTL_PRE_YTB_DAV_VIP_MOSE_OVIS_LASOT_GOT.pth" \
  3c9c128715245401ef6e1806aa5f5fb78c4638d2c1b6bfb22aa509b7f5ab7b68
fetch "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth" \
  "$DST/refiners/sam_hq_vit_h.pth" \
  a7ac14a085326d9fa6199c8c698c4f0e7280afdbb974d2c4660ec60877b45e35
echo "reference weights ready in $DST"
