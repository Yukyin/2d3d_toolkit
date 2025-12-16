#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step1: Prepare Allen Mouse Brain CCFv3 3D template.

Functions:
- Download average_template_25.nrrd (if not present locally)
- Read the original 3D volume (Z, Y, X) and spacing from NRRD
- Resample to a unified voxel spacing (configurable)
- Center-crop to a fixed volume (configurable)
- Save as NIfTI (for Niivue / 3D Slicer / later 2D-slice scripts)

Dependencies:
    pip install nibabel pynrrd scipy requests
"""

import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import nrrd
import requests
from scipy.ndimage import zoom


# ================= Default configuration =================

# Allen 25 µm average template download URL
DEFAULT_ALLEN_URL = (
    "https://download.alleninstitute.org/"
    "informatics-archive/current-release/mouse_ccf/average_template/average_template_25.nrrd"
)

# Default output root directory
DEFAULT_OUT_ROOT = Path("data/allen_3d_data")

# Default target voxel spacing (in mm), 25 µm = 0.025 mm
# If you want to keep the original resolution, set this to (0.025, 0.025, 0.025)
DEFAULT_TARGET_SPACING = (0.05, 0.05, 0.05)  # Slightly downsampled, resulting in a smaller volume

# Default target center-cropped volume size (in voxels)
# Note: this is defined on the resampled voxel grid
DEFAULT_TARGET_SHAPE = (256, 320, 256)  # (Z, Y, X)


# ================= Utility functions =================

def download_file(url: str, dst_path: Path, chunk_size: int = 1024 * 1024):
    """
    Download a file; if it already exists, skip.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        print(f"[download] Already exists, skip: {dst_path}")
        return dst_path

    print(f"[download] Downloading {url} -> {dst_path}")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(dst_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    print(f"[download] Done: {dst_path}")
    return dst_path


def get_spacing_from_nrrd_header(header) -> tuple:
    """
    Parse voxel spacing (sx, sy, sz) in mm from the NRRD header.
    """
    if "space directions" in header:
        dirs = header["space directions"]
        spacing = []
        for d in dirs:
            if d is None:
                spacing.append(1.0)
            else:
                spacing.append(float(np.linalg.norm(d)))
        return tuple(spacing)  # (sx, sy, sz)
    elif "spacing" in header:
        s = float(header["spacing"])
        return (s, s, s)
    else:
        print("[warning] No 'space directions' or 'spacing' in header, default to 1 mm isotropic.")
        return (1.0, 1.0, 1.0)


def resample_volume(data, orig_spacing, target_spacing):
    """
    Generic 3D volume resampling function.
    data: 3D ndarray
    orig_spacing, target_spacing: (sx, sy, sz)
    """
    orig_spacing = np.asarray(orig_spacing, dtype=np.float32)
    target_spacing = np.asarray(target_spacing, dtype=np.float32)

    # Fallback: if spacing is very large (>5), it is likely in micrometers; divide by 1000
    if np.max(orig_spacing) > 5:
        print("[resample_volume] orig_spacing looks like micrometers, dividing by 1000 to convert to mm.")
        orig_spacing = orig_spacing / 1000.0

    zoom_factors = orig_spacing / target_spacing
    print("[resample_volume] orig_spacing (mm):", orig_spacing,
          "target_spacing (mm):", target_spacing,
          "zoom_factors:", zoom_factors)

    if np.any(zoom_factors <= 0):
        raise ValueError(f"invalid zoom_factors: {zoom_factors}")

    data_f = data.astype(np.float32)
    resampled = zoom(data_f, zoom=zoom_factors, order=1)
    return resampled.astype(data.dtype)


def center_crop_3d(data: np.ndarray, target_shape: tuple) -> np.ndarray:
    """
    Center-crop a 3D array (Z, Y, X) to target_shape=(Zt, Yt, Xt).
    If target is larger than the original in some dimension, that dimension is not cropped.
    """
    z, y, x = data.shape
    tz, ty, tx = target_shape

    tz = min(tz, z)
    ty = min(ty, y)
    tx = min(tx, x)

    sz = (z - tz) // 2
    sy = (y - ty) // 2
    sx = (x - tx) // 2

    cropped = data[sz:sz + tz, sy:sy + ty, sx:sx + tx]
    print(f"[crop] Original shape: {data.shape}, cropped shape: {cropped.shape}")
    return cropped


def save_as_nifti_zyx(data_zyx: np.ndarray, spacing_zyx: tuple, out_path: Path):
    """
    Save a (Z, Y, X) array as a NIfTI file:
    - Transpose to (X, Y, Z) for nibabel
    - Write voxel size into the affine
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    z, y, x = data_zyx.shape
    # NIfTI convention: shape is (X, Y, Z)
    data_xyz = np.transpose(data_zyx, (2, 1, 0))

    sz, sy, sx = spacing_zyx
    # Convert to (X, Y, Z) spacing
    spacing_xyz = (sx, sy, sz)

    affine = np.diag(list(spacing_xyz) + [1.0])

    img = nib.Nifti1Image(data_xyz.astype(np.float32), affine)
    nib.save(img, str(out_path))
    print(f"[save] Saved NIfTI: {out_path}, shape (X, Y, Z)={data_xyz.shape}, spacing={spacing_xyz}")


# ================= Main pipeline =================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Step1: Prepare Allen CCFv3 3D template → NIfTI"
    )
    parser.add_argument(
        "--allen-url",
        type=str,
        default=DEFAULT_ALLEN_URL,
        help="Allen template NRRD download URL (usually does not need to be changed).",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=str(DEFAULT_OUT_ROOT),
        help=f"Output root directory (default: {DEFAULT_OUT_ROOT})",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default=None,
        help="Full output NIfTI path; if not provided, use default filename under out-root.",
    )
    parser.add_argument(
        "--target-spacing",
        type=float,
        nargs=3,
        default=None,
        metavar=("SZ", "SY", "SX"),
        help=f"Target voxel spacing (Z Y X), default: {DEFAULT_TARGET_SPACING}",
    )
    parser.add_argument(
        "--target-shape",
        type=int,
        nargs=3,
        default=None,
        metavar=("Z", "Y", "X"),
        help=f"Target volume size (Z Y X), default: {DEFAULT_TARGET_SHAPE}",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    target_spacing = tuple(args.target_spacing) if args.target_spacing is not None else DEFAULT_TARGET_SPACING
    target_shape   = tuple(args.target_shape)   if args.target_shape   is not None else DEFAULT_TARGET_SHAPE

    print("[config] out_root      :", out_root)
    print("[config] target_spacing:", target_spacing)
    print("[config] target_shape  :", target_shape)

    # 1. Download NRRD
    nrrd_path = out_root / "average_template_25.nrrd"
    download_file(args.allen_url, nrrd_path)

    # 2. Read NRRD (Allen NRRD is (Z, Y, X) by default)
    data, header = nrrd.read(str(nrrd_path))
    print(f"[load] NRRD shape: {data.shape}, dtype: {data.dtype}")
    orig_spacing = get_spacing_from_nrrd_header(header)
    print(f"[load] Original spacing (mm): {orig_spacing}")

    # 3. Resample to target spacing
    data_resampled = resample_volume(data, orig_spacing, target_spacing)
    spacing_zyx = np.array(
        [target_spacing[2], target_spacing[1], target_spacing[0]],
        dtype=np.float64
    )

    # 4. Center-crop to target FOV
    data_cropped = center_crop_3d(data_resampled, target_shape)

    # 5. Decide output path
    if args.out_path is not None:
        nii_path = Path(args.out_path)
    else:
        nii_path = out_root / "allen_ccfv3_avg25_resampled_cropped.nii.gz"

    # 6. Save as NIfTI
    save_as_nifti_zyx(data_cropped, spacing_zyx, nii_path)

    print("[done] Allen template is ready:", nii_path)
    print("       Now you can feed it into step2_export_allen_slices_unified.py for multiview slicing.")


if __name__ == "__main__":
    main()



'''
# pattern 1: Keep original resolution and full volume (no cropping)
python step1_prepare_allen_3d_template.py \
  --target-spacing 0.025 0.025 0.025 \
  --target-shape  528 320 456 \
  --out-path data/allen_3d_data/allen_full.nii.gz


# pattern 2: Keep original resolution but crop a central block (smaller FOV)
python step1_prepare_allen_3d_template.py \
  --target-spacing 0.025 0.025 0.025 \
  --target-shape   256 320 256 \
  --out-path data/allen_3d_data/allen_crop.nii.gz



'''
