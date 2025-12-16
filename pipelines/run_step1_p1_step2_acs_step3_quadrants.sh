#!/usr/bin/env bash
set -euo pipefail

# =========================
# Portable paths (repo-root)
# =========================
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA_ROOT="$ROOT/data/allen_3d_data"
CCF_ROOT="$ROOT/data/allen_ccf_acs_quadrants"
SCRIPTS="$ROOT/scripts"   # directory containing step1/step2/step3 *.py

mkdir -p "$DATA_ROOT"
mkdir -p "$CCF_ROOT"

echo "=== Step 1: Prepare 3D Allen template (pattern 1: full-res, full FOV) ==="
python "$SCRIPTS/step1_prepare_allen_3d_template.py" \
  --out-root "$DATA_ROOT" \
  --target-spacing 0.025 0.025 0.025 \
  --target-shape   528 320 456 \
  --out-path "$DATA_ROOT/allen_fullres_fullfov.nii.gz"

echo "=== Step 2: 3D → 2D slices (pattern 2: ACS, axial+coronal+sagittal full slices) ==="
python "$SCRIPTS/step2_export_allen_slices_unified.py" \
  --variant acs \
  --volume-path "$DATA_ROOT/allen_fullres_fullfov.nii.gz" \
  --out-root   "$CCF_ROOT" \
  --target-size 384 512

echo "=== Step 3: Multi-view fusion (pattern 3: use group_quadrants) ==="
# Note: here the inputs are full slices (no *_q0..*_q3). group_quadrants will
# simply treat each filename as a single 'full' tile internally.
python "$SCRIPTS/step3_fuse_multiview_unified.py" \
  --coronal_dir  "$CCF_ROOT/slices_clean_acs/coronal" \
  --sagittal_dir "$CCF_ROOT/slices_clean_acs/sagittal" \
  --axial_dir    "$CCF_ROOT/slices_clean_acs/axial" \
  --out_dir      "$CCF_ROOT/slices_clean_acs/out_fused_quadrants_full" \
  --group_quadrants

echo "=== All done (Step1 p1 + Step2 acs + Step3 quadrant-style fusion). ==="
