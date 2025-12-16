#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step3: Unified multi-view 2D slices -> 3D volume fuser.

Core functions:
- Load 2D slices from three view directories
- Optional: sample a subset of slices (uniform / random)
- Optional: fuse *_q0..*_q3 quadrant tiles back into full slices
- Optional: resample all views to a unified target_shape (voxel count)
- Anisotropic Gaussian filtering to suppress "barcode" slice-to-slice artifacts
- SimpleITK rigid registration to coronal reference
- Weighted-mean / median fusion across views
- Export fused NIfTI volumes (float32 + uint8)

Dependencies:
    pip install numpy pillow nibabel SimpleITK scipy
"""

import os
import glob
import argparse
import random

import numpy as np
from PIL import Image
import nibabel as nib
import SimpleITK as sitk


# ---------- Basic utilities ----------

def read_gray(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32)


def subsample_list(items, k=None, mode="uniform", seed=42):
    """
    Subsample an ordered list `items` (used at the "slice level").

    mode:
      - 'uniform': evenly spaced sampling (including first & last)
      - 'random' : random sampling without replacement (fixed seed)
    """
    n = len(items)
    if (k is None) or (k >= n) or (k <= 0):
        return items

    if mode == "uniform":
        idxs = np.linspace(0, n - 1, k).round().astype(int).tolist()
        return [items[i] for i in idxs]
    elif mode == "random":
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(n), k))
        return [items[i] for i in idxs]
    else:
        raise ValueError(f"Unknown sampling mode: {mode}")


def mosaic_from_quadrants(qdict):
    """
    qdict: subset of {'q0': path, 'q1': path, 'q2': path, 'q3': path}

    Assemble a 2x2 mosaic:
        q0 | q1
        ----+----
        q2 | q3

    If there is only a single 'full', return that full slice.
    Missing quadrants are filled with zeros.
    """
    # If only "full" is provided, just return the full slice
    if "full" in qdict and len(qdict) == 1:
        return read_gray(qdict["full"])

    imgs = {}
    for lab, p in qdict.items():
        if lab in ("q0", "q1", "q2", "q3"):
            imgs[lab] = read_gray(p)

    if not imgs:
        raise RuntimeError("mosaic_from_quadrants: empty or invalid qdict")

    # Unify to the same size (center-crop to the minimal h, w)
    hs = [im.shape[0] for im in imgs.values()]
    ws = [im.shape[1] for im in imgs.values()]
    h_min, w_min = min(hs), min(ws)

    def center_crop(im, hh, ww):
        h, w = im.shape
        top = max((h - hh) // 2, 0)
        left = max((w - ww) // 2, 0)
        return im[top:top+hh, left:left+ww]

    for lab in list(imgs.keys()):
        imgs[lab] = center_crop(imgs[lab], h_min, w_min)

    H_full, W_full = h_min * 2, w_min * 2
    full = np.zeros((H_full, W_full), dtype=np.float32)

    if "q0" in imgs:
        full[0:h_min, 0:w_min] = imgs["q0"]
    if "q1" in imgs:
        full[0:h_min, w_min:2*w_min] = imgs["q1"]
    if "q2" in imgs:
        full[h_min:2*h_min, 0:w_min] = imgs["q2"]
    if "q3" in imgs:
        full[h_min:2*h_min, w_min:2*w_min] = imgs["q3"]

    return full


def stack_dir_to_volume(
    dir_path: str,
    k: int | None = None,
    sample_mode: str = "uniform",
    seed: int = 42,
    group_quadrants: bool = False,
) -> np.ndarray:
    """
    Build a 3D volume (Z,Y,X) from one view directory.

    - group_quadrants=False:
        Each *.png / *.jpg file is treated as one slice;
        sampling is done at "image level".
    - group_quadrants=True:
        Files are grouped by base_name for *_q0..*_q3;
        sampling is done at "slice level", and each group
        is fused into a full slice via mosaic_from_quadrants.
    """
    paths_all = sorted(
        glob.glob(os.path.join(dir_path, "*.png"))
        + glob.glob(os.path.join(dir_path, "*.jpg")),
        key=lambda p: p,
    )
    assert len(paths_all) > 0, f"No images in {dir_path}"

    if not group_quadrants:
        # Original behavior: one image = one slice
        slice_ids = paths_all  # each path is one slice
        slice_ids_sampled = subsample_list(slice_ids, k=k, mode=sample_mode, seed=seed)
        print(
            f"[{os.path.basename(dir_path)}] total_imgs={len(paths_all)}, "
            f"slices_sampled={len(slice_ids_sampled)} (mode={sample_mode}, k={k})"
        )

        planes = [read_gray(p) for p in slice_ids_sampled]

    else:
        # group_quadrants: group by base_name (base_q0, base_q1, ...)
        groups = {}  # base_name -> { 'q0': path, 'q1': path, ... } or {'full': path}
        for p in paths_all:
            fname = os.path.basename(p)
            stem, ext = os.path.splitext(fname)
            if "_q" in stem:
                base, qstr = stem.rsplit("_q", 1)
                qlab = f"q{qstr}"
                if qlab not in ("q0", "q1", "q2", "q3"):
                    continue
                groups.setdefault(base, {})[qlab] = p
            else:
                # no "_q": treat as a full slice
                groups.setdefault(stem, {})["full"] = p

        base_names = sorted(groups.keys())
        base_names_sampled = subsample_list(base_names, k=k, mode=sample_mode, seed=seed)
        print(
            f"[{os.path.basename(dir_path)}] slices_total={len(base_names)}, "
            f"slices_sampled={len(base_names_sampled)} (mode={sample_mode}, k={k})"
        )

        planes = []
        for b in base_names_sampled:
            qdict = groups[b]
            planes.append(mosaic_from_quadrants(qdict))

    vol = np.stack(planes, axis=0)  # (Z, H, W)

    # Normalize to 0..1 using robust percentiles
    if np.any(vol > 0):
        lo, hi = np.percentile(vol[vol > 0], (1, 99))
    else:
        lo, hi = vol.min(), vol.max() + 1e-6
    vol = np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)
    return vol  # (Z,Y,X)


def resize_volume_to_shape(vol_zyx: np.ndarray, target_shape, order=1) -> np.ndarray:
    """
    Resample volume to target_shape (Z,Y,X) in voxel counts.
    If target_shape is None, return the original volume.
    """
    if target_shape is None:
        return vol_zyx
    tz, ty, tx = target_shape
    z, y, x = vol_zyx.shape
    if (z, y, x) == (tz, ty, tx):
        return vol_zyx

    zooms = (
        tz / max(z, 1),
        ty / max(y, 1),
        tx / max(x, 1),
    )
    import scipy.ndimage as ndi

    vol_resized = ndi.zoom(vol_zyx, zoom=zooms, order=order)
    print(f"[resize] {vol_zyx.shape} -> {vol_resized.shape} (zoom={zooms})")
    return vol_resized


def anisotropic_destripe(vol_zyx, sigma_inplane=0.5, sigma_through=2.0):
    """
    Apply stronger Gaussian smoothing along the slice (Z) direction
    to reduce slice-to-slice "barcode" artifacts.
    """
    import scipy.ndimage as ndi

    sigmas = (sigma_through, sigma_inplane, sigma_inplane)  # (Z,Y,X)
    return ndi.gaussian_filter(vol_zyx, sigma=sigmas)


def to_sitk_image(vol_zyx, spacing_xyz=(1.0, 1.0, 1.0)):
    """
    Convert (Z,Y,X) numpy array to SimpleITK Image.

    Internally SimpleITK stores (Z,Y,X), but spacing is in (X,Y,Z).
    """
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0)).astype(np.float32)
    img = sitk.GetImageFromArray(vol_xyz)  # SimpleITK stores (Z,Y,X)
    img.SetSpacing(spacing_xyz)
    return img


def from_sitk_image(img):
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (Z,Y,X)
    return arr


def rigid_register(moving_img, fixed_img, sampling=0.2, interp=sitk.sitkLinear):
    """
    Rigid registration: moving → fixed.
    """
    init_t = sitk.CenteredTransformInitializer(
        fixed_img,
        moving_img,
        sitk.VersorRigid3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(sampling)
    method.SetInterpolator(interp)
    method.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(init_t, inPlace=False)
    final_t = method.Execute(fixed_img, moving_img)
    return final_t


def resample_like(moving_img, fixed_img, transform, interp=sitk.sitkLinear):
    return sitk.Resample(
        moving_img,
        fixed_img,
        transform,
        interp,
        0.0,  # default value
        sitk.sitkFloat32,
    )


def save_nifti(vol_zyx, affine_xyz, out_path, to_uint8=False):
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0))
    if to_uint8:
        v = vol_xyz.copy()
        lo, hi = np.percentile(v, (1, 99))
        v = np.clip((v - lo) / (hi - lo + 1e-6), 0, 1) * 255.0
        img = nib.Nifti1Image(v.astype(np.uint8), affine_xyz)
    else:
        img = nib.Nifti1Image(vol_xyz.astype(np.float32), affine_xyz)
    nib.save(img, out_path)


# ---------- Main pipeline ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coronal_dir",   required=True)
    ap.add_argument("--sagittal_dir",  required=True)
    ap.add_argument("--axial_dir",     required=True)
    ap.add_argument("--out_dir",       required=True)

    # Slice-level sampling controls
    ap.add_argument(
        "--k_coronal",
        type=int,
        default=None,
        help="Number of coronal slices to sample (None = use all).",
    )
    ap.add_argument(
        "--k_sagittal",
        type=int,
        default=None,
        help="Number of sagittal slices to sample (None = use all).",
    )
    ap.add_argument(
        "--k_axial",
        type=int,
        default=None,
        help="Number of axial slices to sample (None = use all).",
    )
    ap.add_argument(
        "--sample_mode",
        type=str,
        default="uniform",
        choices=["uniform", "random"],
        help="Sampling mode: uniform / random.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # Whether to fuse *_q0..*_q3 quadrant tiles back into full slices
    ap.add_argument(
        "--group_quadrants",
        action="store_true",
        help="Group q0/q1/q2/q3 tiles of the same slice and mosaic them before stacking into 3D.",
    )

    # Optional: resample all volumes to a unified voxel shape (Z,Y,X)
    ap.add_argument(
        "--target_shape",
        type=int,
        nargs=3,
        default=None,
        help="Target voxel shape (Z Y X), e.g., 256 384 512; if omitted, keep original shapes.",
    )

    # Fusion & destripe parameters
    ap.add_argument(
        "--coronal_weight",
        type=float,
        default=0.6,
    )
    ap.add_argument(
        "--sagittal_weight",
        type=float,
        default=0.2,
    )
    ap.add_argument(
        "--axial_weight",
        type=float,
        default=0.2,
    )
    ap.add_argument(
        "--sigma_inplane",
        type=float,
        default=0.5,
    )
    ap.add_argument(
        "--sigma_through",
        type=float,
        default=2.0,
    )
    ap.add_argument(
        "--use_median",
        action="store_true",
        help="Use median fusion instead of weighted-mean fusion.",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # 1) Build 3D volumes (Z,Y,X) for three views, with sampling + optional quadrant fusion
    vol_cor = stack_dir_to_volume(
        args.coronal_dir,
        k=args.k_coronal,
        sample_mode=args.sample_mode,
        seed=args.seed,
        group_quadrants=args.group_quadrants,
    )
    vol_sag = stack_dir_to_volume(
        args.sagittal_dir,
        k=args.k_sagittal,
        sample_mode=args.sample_mode,
        seed=args.seed,
        group_quadrants=args.group_quadrants,
    )
    vol_axi = stack_dir_to_volume(
        args.axial_dir,
        k=args.k_axial,
        sample_mode=args.sample_mode,
        seed=args.seed,
        group_quadrants=args.group_quadrants,
    )

    # 2) Optional: resample to unified voxel shape (target_shape)
    vol_cor = resize_volume_to_shape(vol_cor, args.target_shape, order=1)
    vol_sag = resize_volume_to_shape(vol_sag, args.target_shape, order=1)
    vol_axi = resize_volume_to_shape(vol_axi, args.target_shape, order=1)

    # 3) Anisotropic destriping
    vol_cor_ds = anisotropic_destripe(
        vol_cor, args.sigma_inplane, args.sigma_through * 0.5
    )  # slightly weaker along Z for coronal view
    vol_sag_ds = anisotropic_destripe(
        vol_sag, args.sigma_inplane, args.sigma_through
    )
    vol_axi_ds = anisotropic_destripe(
        vol_axi, args.sigma_inplane, args.sigma_through
    )

    # 4) Convert to SimpleITK & rigidly register to coronal reference
    spacing_xyz = (1.0, 1.0, 1.0)
    img_cor = to_sitk_image(vol_cor_ds, spacing_xyz)
    img_sag = to_sitk_image(vol_sag_ds, spacing_xyz)
    img_axi = to_sitk_image(vol_axi_ds, spacing_xyz)

    t_sag = rigid_register(img_sag, img_cor, sampling=0.2)
    t_axi = rigid_register(img_axi, img_cor, sampling=0.2)
    img_sag_r = resample_like(img_sag, img_cor, t_sag, interp=sitk.sitkLinear)
    img_axi_r = resample_like(img_axi, img_cor, t_axi, interp=sitk.sitkLinear)

    # 5) Convert back to numpy (Z,Y,X), shapes must match
    cor_r = from_sitk_image(img_cor)
    sag_r = from_sitk_image(img_sag_r)
    axi_r = from_sitk_image(img_axi_r)
    assert cor_r.shape == sag_r.shape == axi_r.shape, \
        f"shape mismatch: {cor_r.shape} vs {sag_r.shape} vs {axi_r.shape}"

    # 6) Fusion
    if args.use_median:
        fused = np.median(np.stack([cor_r, sag_r, axi_r], axis=0), axis=0)
    else:
        w0, w1, w2 = (
            args.coronal_weight,
            args.sagittal_weight,
            args.axial_weight,
        )
        s = max(w0 + w1 + w2, 1e-6)
        fused = (w0 * cor_r + w1 * sag_r + w2 * axi_r) / s

    # 7) Save outputs (float32 + uint8)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    save_nifti(
        cor_r,
        affine,
        os.path.join(args.out_dir, "coronal_registered.nii.gz"),
        to_uint8=False,
    )
    save_nifti(
        sag_r,
        affine,
        os.path.join(args.out_dir, "sagittal_registered.nii.gz"),
        to_uint8=False,
    )
    save_nifti(
        axi_r,
        affine,
        os.path.join(args.out_dir, "axial_registered.nii.gz"),
        to_uint8=False,
    )
    save_nifti(
        fused,
        affine,
        os.path.join(args.out_dir, "fused_float32.nii.gz"),
        to_uint8=False,
    )
    save_nifti(
        fused,
        affine,
        os.path.join(args.out_dir, "fused_uint8.nii.gz"),
        to_uint8=True,
    )

    print("[done] saved to:", args.out_dir)
    print("   - fused_float32.nii.gz (full dynamic range, for further processing)")
    print("   - fused_uint8.nii.gz   (ready to view in Niivue / 3D Slicer)")



if __name__ == "__main__":
    main()




'''

# Pattern 1: use all slices from three views (no sampling)
python step3_fuse_multiview_unified.py \
  --coronal_dir  data/allen_ccf/slices_clean/coronal \
  --sagittal_dir data/allen_ccf/slices_clean/sagittal \
  --axial_dir    data/allen_ccf/slices_clean/axial \
  --out_dir      data/allen_ccf/slices_clean/out_fused


# Pattern 2: sample fixed # of slices per view + resample to target_shape
python step3_fuse_multiview_unified.py \
  --coronal_dir  data/allen_ccf/slices_clean/coronal \
  --sagittal_dir data/allen_ccf/slices_clean/sagittal \
  --axial_dir    data/allen_ccf/slices_clean/axial \
  --out_dir      data/allen_ccf/slices_clean/out_fused_k100_sv-1 \
  --k_coronal 100 --k_sagittal 100 --k_axial 100 \
  --sample_mode random --seed 123 \
  --target_shape 256 384 512


# Pattern 3: 4-quadrant patches (q0..q3) fused back to full slices, full-volume fusion
python step3_fuse_multiview_unified.py \
  --coronal_dir  data/allen_ccf/slices_4clean_nob/coronal \
  --sagittal_dir data/allen_ccf/slices_4clean_nob/sagittal \
  --axial_dir    data/allen_ccf/slices_4clean_nob/axial \
  --out_dir      data/allen_ccf/slices_4clean_nob/out_fused_quadrants-1 \
  --group_quadrants


# Pattern 4: 4-quadrant patches + sampling, then fuse
python step3_fuse_multiview_unified.py \
  --coronal_dir  data/allen_ccf/slices_4clean_nob/coronal \
  --sagittal_dir data/allen_ccf/slices_4clean_nob/sagittal \
  --axial_dir    data/allen_ccf/slices_4clean_nob/axial \
  --out_dir      data/allen_ccf/slices_4clean_nob/out_fused_quadrants_k100_sv-1 \
  --k_coronal 100 --k_sagittal 100 --k_axial 100 \
  --sample_mode random --seed 123 \
  --group_quadrants

'''