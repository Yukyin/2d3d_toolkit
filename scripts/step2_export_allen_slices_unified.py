#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step2: Unified Allen 3D → 2D slice exporter.

Core functions:
- Load a 3D Allen CCFv3 (or any NIfTI) template volume
- Perform per-slice foreground detection and bbox cropping with optional jitter
- Support multiple export variants:
  - clean: single-view (coronal) full-brain slices with letterbox padding
  - acs: axial + coronal + sagittal full-brain slices
  - 4acs: quarter-field patches from axial/coronal/sagittal slices (grid4 mode)
  - 4acs_nob: quarter-field patches after 3D foreground cropping, stretched (no black borders)
- Resize / pad each slice to a fixed target resolution (H × W)
- Optional oblique views via small random 3D rotations (disabled by default)

Dependencies:
    pip install nibabel numpy pillow tqdm scipy
    
"""

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import rotate as nd_rotate


# ========= Default config (override via CLI if needed) =========

# Default 3D volume path
VOLUME_PATH = "data/allen_3d_data/allen_ccfv3_avg25_resampled_cropped.nii.gz"

# Default output root
OUT_ROOT = Path("data/allen_ccf")

# Default target 2D image size
TARGET_H, TARGET_W = 384, 512

# bbox / filtering parameters
BG_PERCENTILE      = 5.0
MARGIN_PIXELS      = 16
MIN_BRAIN_FRACTION = 0.01
JITTER_FRAC        = 0.05

# 1/4 patch related parameters
COVERAGE_FRAC      = 0.25
COVERAGE_JITTER    = 0.4
COVERAGE_AR_RANGE  = (0.7, 1.4)

# Small 3D rotations (disabled by default; enable for oblique views)
ENABLE_OBLIQUE = False
N_OBLIQUE      = 0
OBL_MAX_DEG    = 10.0
OBL_AXES       = [0, 1, 2]

SEED = 42

# ======================================


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def load_volume(path: str):
    """
    Load a 3D volume (assumed NIfTI), return data (X,Y,Z) and spacing.
    """
    print(f"[load] {path}")
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)  # (X,Y,Z)
    spacing = img.header.get_zooms()[:3]
    print(f"[load] shape(X,Y,Z)={data.shape}, spacing={spacing}, dtype={data.dtype}")
    return data, spacing


def global_normalize_to_u8(vol: np.ndarray) -> np.ndarray:
    """
    Global normalization to [0,255] uint8 for saving slices.
    """
    data = vol.copy()
    fg = data[data > 0]
    if fg.size == 0:
        vmin, vmax = data.min(), data.max()
    else:
        vmin, vmax = np.percentile(fg, (1.0, 99.0))
    data = (data - vmin) / (vmax - vmin + 1e-6)
    data = np.clip(data, 0.0, 1.0)
    return (data * 255.0).astype(np.uint8)


def crop_volume_foreground(vol_u8: np.ndarray, thr: int = 1, margin: int = 2) -> np.ndarray:
    """
    Find a global non-zero bbox over 3D (X,Y,Z), add a margin, and crop black borders.
    Used for variant = "4acs_nob".
    """
    mask = vol_u8 > thr
    if not np.any(mask):
        print("[crop_volume_foreground] volume is all <= thr, skip cropping.")
        return vol_u8

    xs, ys, zs = np.where(mask)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    z0, z1 = zs.min(), zs.max()

    x0 = max(x0 - margin, 0)
    y0 = max(y0 - margin, 0)
    z0 = max(z0 - margin, 0)
    x1 = min(x1 + margin, vol_u8.shape[0] - 1)
    y1 = min(y1 + margin, vol_u8.shape[1] - 1)
    z1 = min(z1 + margin, vol_u8.shape[2] - 1)

    cropped = vol_u8[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
    print(
        f"[crop_volume_foreground] crop to X[{x0}:{x1}], "
        f"Y[{y0}:{y1}], Z[{z0}:{z1}], new shape={cropped.shape}"
    )
    return cropped


def compute_bbox(slice2d: np.ndarray,
                 bg_percentile: float,
                 min_frac: float):
    """
    Compute foreground bbox on a 2D slice based on intensity threshold.
    """
    h, w = slice2d.shape
    fg = slice2d[slice2d > 0]
    if fg.size == 0:
        return None
    thr = np.percentile(fg, bg_percentile)
    mask = slice2d > thr
    if mask.sum() < min_frac * mask.size:
        return None
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    if ys.size == 0 or xs.size == 0:
        return None
    y0, y1 = int(ys[0]), int(ys[-1])
    x0, x1 = int(xs[0]), int(xs[-1])
    return y0, y1, x0, x1


def expand_bbox(y0, y1, x0, x1, H, W, margin: int):
    """
    Add a margin around bbox.
    """
    y0 = max(y0 - margin, 0)
    y1 = min(y1 + margin, H - 1)
    x0 = max(x0 - margin, 0)
    x1 = min(x1 + margin, W - 1)
    return y0, y1, x0, x1


def jitter_bbox(y0, y1, x0, x1, H, W, frac: float):
    """
    Randomly jitter the bbox.
    """
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    max_dy = int(frac * h)
    max_dx = int(frac * w)
    dy = random.randint(-max_dy, max_dy) if max_dy > 0 else 0
    dx = random.randint(-max_dx, max_dx) if max_dx > 0 else 0
    ny0 = min(max(y0 + dy, 0), H - h)
    nx0 = min(max(x0 + dx, 0), W - w)
    return ny0, ny0 + h - 1, nx0, nx0 + w - 1


def letterbox_resize(img2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Keep aspect ratio, pad with black to target size.
    Used in: clean, acs, 4acs.
    """
    h, w = img2d.shape
    scale = min(target_h / h, target_w / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    im = Image.fromarray(img2d)
    im = im.resize((new_w, new_h), resample=Image.BILINEAR)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = np.asarray(im)
    return canvas


def stretch_resize(img2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Directly stretch to target size, do not preserve aspect ratio, no black border.
    Used in: 4acs_nob.
    """
    im = Image.fromarray(img2d)
    im = im.resize((target_w, target_h), resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def crop_coverage(
    y0, y1, x0, x1,
    mode: str,
    frac: float
) -> List[Tuple[int, int, int, int, str]]:
    """
    Take several patches inside a bbox:
    - mode == None / "full": return the whole bbox
    - mode == "grid4": return 4 quadrant patches (with random area / aspect ratio jitter)
    """
    H = y1 - y0 + 1
    W = x1 - x0 + 1
    boxes: List[Tuple[int, int, int, int, str]] = []

    # No patch mode: use the whole bbox
    if mode is None or mode == "full" or frac is None or frac <= 0.0:
        boxes.append((y0, y1, x0, x1, "full"))
        return boxes

    # 4-quadrant mode
    assert mode == "grid4"
    lo = max(0.01, frac * (1.0 - COVERAGE_JITTER))
    hi = min(0.99, frac * (1.0 + COVERAGE_JITTER))
    frac_eff = random.uniform(lo, hi)

    target_area = H * W * frac_eff
    ar = random.uniform(*COVERAGE_AR_RANGE)   # h/w
    th = int(round(np.sqrt(target_area * ar)))
    tw = int(round(np.sqrt(target_area / ar)))
    th = max(1, min(th, H))
    tw = max(1, min(tw, W))

    yc = (y0 + y1) // 2
    xc = (x0 + x1) // 2
    quads_full = [
        (y0,     yc,     x0,     xc,     "q0"),  # top-left
        (y0,     yc,     xc + 1, x1,     "q1"),  # top-right
        (yc + 1, y1,     x0,     xc,     "q2"),  # bottom-left
        (yc + 1, y1,     xc + 1, x1,     "q3"),  # bottom-right
    ]

    for (Y0, Y1, X0, X1, lab) in quads_full:
        hq = Y1 - Y0 + 1
        wq = X1 - X0 + 1
        if hq <= 0 or wq <= 0:
            continue
        hh = min(th, hq)
        ww = min(tw, wq)
        cy = (Y0 + Y1) // 2
        cx = (X0 + X1) // 2
        yy0 = max(cy - hh // 2, Y0)
        xx0 = max(cx - ww // 2, X0)
        yy1 = min(yy0 + hh - 1, Y1)
        xx1 = min(xx0 + ww - 1, X1)
        boxes.append((yy0, yy1, xx0, xx1, lab))

    if not boxes:
        boxes.append((y0, y1, x0, x1, "full"))
    return boxes


def random_small_rotate3d(vol: np.ndarray,
                          max_deg: float = 10.0,
                          axes: List[int] = [0, 1, 2]) -> np.ndarray:
    """
    Apply small random 3D rotations to generate oblique views.
    (Currently ENABLE_OBLIQUE = False by default.)
    """
    v = vol.copy()
    pairs = [(0, 1), (1, 2), (0, 2)]
    for (a, b) in pairs:
        if a in axes or b in axes:
            angle = random.uniform(-max_deg, max_deg)
            v = nd_rotate(
                v,
                angle=angle,
                axes=(a, b),
                reshape=False,
                order=1,
                mode="constant",
                cval=0.0
            )
    return v


def export_one_volume(
    vol_u8: np.ndarray,
    out_root: Path,
    axes: List[int],
    variant: str,
    patch_mode: str | None,
    resize_mode: str,
    prefix: str = ""
):
    """
    Generic export:
    - axes: list of 0/1/2
    - patch_mode: None/"full"/"grid4"
    - resize_mode: "letterbox" or "stretch"
    """
    X, Y, Z = vol_u8.shape

    if resize_mode == "letterbox":
        resize_fn = letterbox_resize
    else:
        resize_fn = stretch_resize

    for axis in axes:
        if axis == 0:
            num_slices = X
            axis_name = "sagittal"
        elif axis == 1:
            num_slices = Y
            axis_name = "coronal"
        else:
            num_slices = Z
            axis_name = "axial"

        out_dir = out_root / axis_name
        out_dir.mkdir(parents=True, exist_ok=True)

        pbar = tqdm(range(num_slices), desc=f"{variant}:{prefix}{axis_name}")
        saved, skipped = 0, 0

        for idx in pbar:
            if axis == 0:
                s2d = vol_u8[idx, :, :]
            elif axis == 1:
                s2d = vol_u8[:, idx, :]
            else:
                s2d = vol_u8[:, :, idx]

            H, W = s2d.shape
            bbox = compute_bbox(s2d, BG_PERCENTILE, MIN_BRAIN_FRACTION)
            if bbox is None:
                skipped += 1
                continue

            y0, y1, x0, x1 = bbox
            y0, y1, x0, x1 = expand_bbox(y0, y1, x0, x1, H, W, MARGIN_PIXELS)
            y0, y1, x0, x1 = jitter_bbox(y0, y1, x0, x1, H, W, JITTER_FRAC)

            boxes = crop_coverage(y0, y1, x0, x1, patch_mode, COVERAGE_FRAC)

            for (yy0, yy1, xx0, xx1, lab) in boxes:
                crop = s2d[yy0:yy1 + 1, xx0:xx1 + 1]
                out_img = resize_fn(crop, TARGET_H, TARGET_W)
                if lab not in ("full", "", None):
                    fname = f"{prefix}{axis_name}_{idx:03d}_{lab}.png"
                else:
                    fname = f"{prefix}{axis_name}_{idx:03d}.png"
                Image.fromarray(out_img).save(str(out_dir / fname))
                saved += 1

        print(
            f"[export-{variant}] {axis_name}: "
            f"saved={saved}, skipped={skipped}, out={out_dir}"
        )


def main():
    # Declare globals before using them
    global VOLUME_PATH, OUT_ROOT, TARGET_H, TARGET_W

    parser = argparse.ArgumentParser(
        description="Unified Allen 3D → 2D slice exporter."
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="clean",
        choices=["clean", "acs", "4acs", "4acs_nob"],
        help="Slice mode: clean / acs / 4acs / 4acs_nob",
    )
    parser.add_argument(
        "--volume-path",
        type=str,
        default=None,  # do not directly use VOLUME_PATH
        help="Input 3D volume path (default: preprocessed Allen NIfTI).",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=None,  # do not directly use OUT_ROOT
        help="Output root directory (subdirs will be created inside).",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        nargs=2,
        default=None,  # do not directly use TARGET_H, TARGET_W
        help="Output 2D image size: H W (default 384 512).",
    )
    args = parser.parse_args()

    # Override defaults with CLI args if provided
    if args.volume_path is not None:
        VOLUME_PATH = args.volume_path
    if args.out_root is not None:
        OUT_ROOT = Path(args.out_root)
    if args.target_size is not None:
        TARGET_H, TARGET_W = args.target_size

    variant = args.variant
    set_seed(SEED)

    # ===== Behavior by variant =====
    if variant == "clean":
        axes = [1]              # single axis (change to 0/2 if desired)
        patch_mode = None       # full slice
        resize_mode = "letterbox"
        out_dir = OUT_ROOT / "slices_clean"

    elif variant == "acs":
        axes = [0, 1, 2]        # three orthogonal axes
        patch_mode = None
        resize_mode = "letterbox"
        out_dir = OUT_ROOT / "slices_clean_acs"

    elif variant == "4acs":
        axes = [0, 1, 2]
        patch_mode = "grid4"    # 4 quarter patches per slice
        resize_mode = "letterbox"
        out_dir = OUT_ROOT / "slices_4clean"

    else:  # "4acs_nob"
        axes = [0, 1, 2]
        patch_mode = "grid4"
        resize_mode = "stretch"  # stretch, no black borders
        out_dir = OUT_ROOT / "slices_4clean_nob"

    out_dir.mkdir(parents=True, exist_ok=True)

    # ===== Load 3D volume =====
    vol, _ = load_volume(VOLUME_PATH)
    vol_u8 = global_normalize_to_u8(vol)

    # Only 4acs_nob requires cropping black borders at 3D level
    if variant == "4acs_nob":
        vol_u8 = crop_volume_foreground(vol_u8, thr=1, margin=2)

    # Export orthogonal slices
    export_one_volume(
        vol_u8,
        out_dir,
        axes=axes,
        variant=variant,
        patch_mode=patch_mode,
        resize_mode=resize_mode,
        prefix="",
    )

    # Optionally export oblique views (currently disabled)
    if ENABLE_OBLIQUE and N_OBLIQUE > 0:
        for k in range(N_OBLIQUE):
            v_rot = random_small_rotate3d(
                vol,
                max_deg=OBL_MAX_DEG,
                axes=OBL_AXES
            )
            v_rot_u8 = global_normalize_to_u8(v_rot)
            if variant == "4acs_nob":
                v_rot_u8 = crop_volume_foreground(v_rot_u8, thr=1, margin=2)
            export_one_volume(
                v_rot_u8,
                out_dir / f"oblique_{k:02d}",
                axes=axes,
                variant=variant,
                patch_mode=patch_mode,
                resize_mode=resize_mode,
                prefix=f"obl{k:02d}_",
            )


if __name__ == "__main__":
    main()


'''

# pattern 1: clean (single-view, centered brain, letterbox-padded)
python step2_export_allen_slices_unified.py \
  --variant clean \
  --volume-path data/allen_3d_data/allen_ccfv3_avg25_resampled_cropped.nii.gz \
  --out-root   data/allen_ccf \
  --target-size 384 512


# pattern 2: acs (axial + coronal + sagittal full slices)
python step2_export_allen_slices_unified.py \
  --variant acs \
  --volume-path data/allen_3d_data/allen_ccfv3_avg25_resampled_cropped.nii.gz \
  --out-root   data/allen_ccf \
  --target-size 384 512


# pattern 3: 4acs (1/4 patches from each axial/coronal/sagittal slice, padded)
python step2_export_allen_slices_unified.py \
  --variant 4acs \
  --volume-path data/allen_3d_data/allen_ccfv3_avg25_resampled_cropped.nii.gz \
  --out-root   data/allen_ccf \
  --target-size 384 512


# pattern 4: 4acs_nob (1/4 patches, no black borders: volume-level crop + stretch)
python step2_export_allen_slices_unified.py \
  --variant 4acs_nob \
  --volume-path data/allen_3d_data/allen_ccfv3_avg25_resampled_cropped.nii.gz \
  --out-root   data/allen_ccf \
  --target-size 384 512


'''
