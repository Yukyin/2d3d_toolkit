#!/usr/bin/env bash
set -euo pipefail

# =========================
# Portable paths (repo-root)
# =========================
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA_ROOT="$ROOT/data/allen_3d_data"
CCF_ROOT="$ROOT/data/allen_ccf_4acsnob_full"
SCRIPTS="$ROOT/scripts"   # directory containing step1/step2/step3 *.py

mkdir -p "$DATA_ROOT"
mkdir -p "$CCF_ROOT"

echo "=== Step 1: Prepare 3D Allen template (pattern 1: full-res, full FOV) ==="
python "$SCRIPTS/step1_prepare_allen_3d_template.py" \
  --out-root "$DATA_ROOT" \
  --target-spacing 0.025 0.025 0.025 \
  --target-shape   528 320 456 \
  --out-path "$DATA_ROOT/allen_fullres_fullfov.nii.gz"

echo "=== Step 2: 3D → 2D slices (pattern 4: 4acs_nob, quarter patches + no black borders) ==="
python "$SCRIPTS/step2_export_allen_slices_unified.py" \
  --variant 4acs_nob \
  --volume-path "$DATA_ROOT/allen_fullres_fullfov.nii.gz" \
  --out-root   "$CCF_ROOT" \
  --target-size 384 512

echo "=== Step 3: Multi-view fusion (pattern 1: full multi-view recon, no sampling) ==="
# Here each patch tile is treated as an independent slice along Z for each view.
python "$SCRIPTS/step3_fuse_multiview_unified.py" \
  --coronal_dir  "$CCF_ROOT/slices_4clean_nob/coronal" \
  --sagittal_dir "$CCF_ROOT/slices_4clean_nob/sagittal" \
  --axial_dir    "$CCF_ROOT/slices_4clean_nob/axial" \
  --out_dir      "$CCF_ROOT/slices_4clean_nob/out_fused_full"

echo "=== All done (Step1 p1 + Step2 4acs_nob + Step3 full-view fusion). ==="
