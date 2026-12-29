#!/usr/bin/env bash
# Level, render and read PHerc1203 surfaces with Studio on one NVIDIA GPU.
#
#   bash scripts/studio_pherc1203.sh [work_dir] [mesh ...]
#
# Needs Linux, git, curl, about 40 GB of disk and an NVIDIA driver with CUDA 12.8 (24 GB
# of GPU memory is ample; a 3090 or 4090 will do).
# Everything goes in work_dir, nothing is installed system-wide. Safe to rerun: finished
# surfaces are skipped. The small maps to send back are in work_dir/results.tgz.
# Studio's weights are CC BY-NC 4.0 and are downloaded from its author's release.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(realpath -m "${1:-$REPO/work/studio}"); shift || true
MESHES=("$@")
if [ ${#MESHES[@]} -eq 0 ]; then
  MESHES=(auto_grown_20250929222256117 auto_grown_20250930104534929
          auto_grown_20251005230118636 auto_grown_20250930000321811
          auto_grown_20251005230830031 auto_grown_20251005231446965
          auto_grown_20251005221856743)
fi
DEVICE=${DEVICE:-cuda} BATCH=${BATCH:-8}
PROFILE=studio@softloss-20261023
INK_SDK=74a821703246a1433b191b881da77c33d8343b38
BUCKET=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
mkdir -p "$WORK/results" "$WORK/chunks"
cd "$REPO"

if [ ! -e "$WORK/env/ready" ]; then
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --clear --python 3.12 "$WORK/env"
  uv pip install -q --python "$WORK/env/bin/python" -r requirements.txt \
    opencv-python-headless torch==2.10.0 \
    "ink-sdk[studio,fetch,render] @ git+https://github.com/LimeGS/ink-sdk@$INK_SDK"
  touch "$WORK/env/ready"
fi
PY="$WORK/env/bin/python"
if [ "$DEVICE" = cuda ]; then
  "$PY" -c 'import torch; assert torch.cuda.is_available(), "no CUDA device"; print(torch.cuda.get_device_name(0))'
fi
"$WORK/env/bin/ink-sdk" fetch -p "$PROFILE" --models-dir "$WORK/models"

for n in "${MESHES[@]}"; do
  d="$WORK/$n"; [ -e "$WORK/results/$n.npz" ] && { echo "skip $n"; continue; }
  mkdir -p "$d/raw"; ln -sfn "$WORK/chunks" "$d/chunks"
  if [ ! -e "$d/sv.zarr/ready" ]; then
    for f in x.tif y.tif z.tif meta.json; do
      curl -fsS --retry 5 -o "$d/raw/$f" "$BUCKET/PHerc1203/segments/raw/$n/$f"
    done
    "$PY" third_party/inkrepro/level_tifxyz.py "$d/raw" "$d/level.tifxyz"
    "$PY" - "$n" "$d" <<'PYEOF'
import json, sys
r = json.load(open("rendering/recipes/PHerc1203_29mm.json"))
r.pop("expected")
r.update(name=sys.argv[1], mesh_prefix=sys.argv[2] + "/level.tifxyz")
json.dump(r, open(sys.argv[2] + "/recipe.json", "w"))
PYEOF
    "$PY" scripts/render_surface.py render --no-lock --recipe "$d/recipe.json" --work "$d" --out "$d"
    "$PY" scripts/render_surface.py export --npy "$d/sv_$n.npy" --out "$d/sv.zarr"
    touch "$d/sv.zarr/ready"
  fi
  read_with_studio() {
    "$WORK/env/bin/ink-sdk" infer -p "$PROFILE" --surface-volume "$1" --voxel-um 9.362 \
      --models-dir "$WORK/models" --out "$2" --overwrite --device "$DEVICE" --batch "$BATCH" \
      --scroll PHerc1203 --segment "$n" --on-degenerate warn ${ROI:+--roi "$ROI"}
  }
  read_with_studio "$d/sv.zarr" "$d/studio"
  # control: the 16 layers Studio reads, in a fixed random order. Signal that survives
  # this does not depend on the depth structure of the sheet.
  "$PY" - "$d/sv_$n.npy" "$d/sv_permuted.npy" <<'PYEOF'
import sys
import numpy as np
v = np.load(sys.argv[1])
order = np.arange(len(v))
order[8:24] = np.random.default_rng(1203).permutation(order[8:24])
np.save(sys.argv[2], v[order])
PYEOF
  rm -rf "$d/sv_permuted.zarr"
  "$PY" scripts/render_surface.py export --npy "$d/sv_permuted.npy" --out "$d/sv_permuted.zarr"
  read_with_studio "$d/sv_permuted.zarr" "$d/studio_permuted"
  rm -rf "$d/sv_permuted.npy" "$d/sv_permuted.zarr"
  # full maps stay in work_dir; results get 4x smaller uint8 copies (37 um per pixel)
  "$PY" - "$n" "$d" "$WORK/results/$n.npz" <<'PYEOF'
import os, sys
import cv2, numpy as np
n, d, out = sys.argv[1:]
small = lambda a: cv2.resize(a.astype("f4"), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
q = lambda a: (np.clip(small(a), 0, 1) * 255).round().astype("u1")
maps = {k + s: q(np.load(f"{d}/studio{s}/{f}.npy")) for s in ("", "_permuted")
        for k, f in (("forward", "probability"), ("reverse", "probability_reverse"))}
maps["mask"] = q(np.load(f"{d}/mask_{n}.npy") > 0)
np.savez_compressed(out + ".tmp.npz", **maps)
os.replace(out + ".tmp.npz", out)
PYEOF
  cp "$d/studio/INK_SDK_RECEIPT.json" "$WORK/results/$n.receipt.json"
  echo "DONE $n"
done
tar czf "$WORK/results.tgz" -C "$WORK" results
ls -lh "$WORK/results.tgz"
