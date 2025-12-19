# 3D↔2D Toolkit (Generic 3D↔2D Pipeline)

This repo provides a small, reproducible pipeline for working with a **3D reference volume**.

![Overview](assets/overview.png)

It supports: preparing a 3D volume, exporting multi-view 2D slices (optional 1/N patches), and fusing slices back into a 3D reconstruction.

1. **Step 1** – Prepare a 3D volume.
2. **Step 2** – Export **multi-view 2D slices**, with optional 1/N patches.
3. **Step 3** – Fuse **multi-view 2D slices back into a 3D volume** via rigid registration and view fusion.

The toolkit is useful for:
- Generating standardized 2D slice datasets for training vision models.
- Studying multi-view reconstruction or registration from 2D slices.
- Testing robustness of 3D reconstruction from sparse or partial 2D coverage.


---

## 1. Environment & Dependencies

Tested on Linux with Python ≥ 3.10.

### 1.1 Create a virtual environment (recommended)

```bash
conda create -n toolkit-2d3d python=3.10 -y
conda activate toolkit-2d3d
```


### 1.2 Install dependencies

```bash
cd /path/to/2d3d_toolkit
pip install -r requirements.txt
```

---

## 2. Directory Layout

The repo uses the following layout:

```text
<ROOT>/                         # repo root (this repository)
  scripts/
    step1_prepare_allen_3d_template.py
    step2_export_allen_slices_unified.py
    step3_fuse_multiview_unified.py
  pipelines/
    run_step1_p1_step2_acs_step3_full.sh
    run_step1_p1_step2_acs_step3_quadrants.sh
    run_step1_p1_step2_4acs_nob_step3_full.sh
    run_step1_p1_step2_4acs_nob_step3_quadrants.sh
  data/                   
  README.md
  requirements.txt
  .gitignore
```

All **end-to-end runs** are done via the `pipelines/*.sh` scripts (recommended).
Each pipeline script is **path-portable**, so you can run it from any working directory.

---

## 3. Quickstart

From the repo root:

```bash
chmod +x pipelines/*.sh
```

### Recommended first run

```bash
bash pipelines/run_step1_p1_step2_acs_step3_full.sh
```

This performs:
- Step 1: prepare a 3D NIfTI volume under `data/allen_3d_data/`
- Step 2: export full slices (`acs`) under `data/allen_ccf_acs_full/slices_clean_acs/`
- Step 3: fuse three views into a 3D volume under `data/allen_ccf_acs_full/slices_clean_acs/out_fused_full/`

After it finishes, you should see fused outputs such as `fused_uint8.nii.gz` and `fused_float32.nii.gz`.

---

## 4. Pipelines (4 ready-made end-to-end runners)

Each pipeline runs Step1 → Step2 → Step3 with a common configuration. The four `.sh` runners write to different output folders, so they do not interfere with each other and can be launched in parallel for comparison.

### 4.1 Step1 p1 + Step2 `acs` + Step3 full fusion 

This is identical to the Quickstart.

```bash
bash pipelines/run_step1_p1_step2_acs_step3_full.sh
```

- Exports three full views (axial, coronal, sagittal).
- Fuses the three views into a 3D volume.

### 4.2 Step1 p1 + Step2 `acs` + Step3 “quadrant-style” fusion

```bash
bash pipelines/run_step1_p1_step2_acs_step3_quadrants.sh
```

- Uses the same `acs` full-slice outputs.
- Runs the Step3 code-path with `--group_quadrants` enabled.

### 4.3 Step1 p1 + Step2 `4acs_nob` + Step3 full fusion

```bash
bash pipelines/run_step1_p1_step2_4acs_nob_step3_full.sh
```

- Exports quadrant tiles (`q0..q3`) per slice and view, with no borders.
- Treats each tile image as an independent slice during fusion (useful for patch-based experiments).

### 4.4 Step1 p1 + Step2 `4acs_nob` + Step3 quadrant fusion

```bash
bash pipelines/run_step1_p1_step2_4acs_nob_step3_quadrants.sh
```

- Exports quadrant tiles (`q0..q3`) per slice and view.
- Uses `--group_quadrants` to mosaic `q0..q3` back into full slices before multi-view fusion.

---

## 5. Outputs (what to expect)

Typical output tree:

```text
data/
  allen_3d_data/
    *.nii.gz
    *.nrrd 

  allen_ccf_acs_full/
    slices_clean_acs/{axial,coronal,sagittal}/*.png
    slices_clean_acs/out_fused_full/*.nii.gz

  allen_ccf_acs_quadrants/
    slices_clean_acs/{axial,coronal,sagittal}/*.png
    slices_clean_acs/out_fused_quadrants_full/*.nii.gz

  allen_ccf_4acsnob_full/
    slices_4clean_nob/{axial,coronal,sagittal}/*_q*.png
    slices_4clean_nob/out_fused_full/*.nii.gz

  allen_ccf_4acsnob_quadrants/
    slices_4clean_nob/{axial,coronal,sagittal}/*_q*.png
    slices_4clean_nob/out_fused_quadrants_full/*.nii.gz
```

### Visualize the fused volume (Niivue web demo)

You can quickly inspect the Step3 output in your browser using Niivue’s multiplanar demo:

1. Open the Niivue demo: https://niivue.com/demos/features/basic.multiplanar.html
2. Click **Open** and load one of:
   - `fused_uint8.nii.gz` (recommended for quick viewing)
   - `fused_float32.nii.gz` (full dynamic range)
3. Use the axial/coronal/sagittal panes to verify the fused 3D volume looks reasonable.

Tip: If your browser cannot open `.nii.gz` directly, unzip to `.nii` first and load the `.nii` file.


---

## 6. Notes & Tips

- **Runtime**: Step 1 and Step 3 do most of the heavy lifting.
- **Memory**: full-res volumes are large. If memory is tight, use a coarser spacing and shape in the pipeline scripts.
- **Debugging**: start with `acs` and full fusion. Once that works, try `4acs_nob` variants.
- **Viewing outputs**: use 3D Slicer, ITK-SNAP, or Niivue to inspect `fused_uint8.nii.gz` and `fused_float32.nii.gz`.

---

## 7. How to cite

If you use this toolkit in academic work, a simple BibTeX entry you can paste into your paper is:

```bibtex
@misc{2d3d_toolkit,
  title   = {Generic 3D↔2D slicing and multiview fusion toolkit},
  author  = {Yuyan Chen},
  year    = {2025},
  version = {1.0.0},
  url     = {https://github.com/Yukyin/2d3d_toolkit}
}
```

Then cite it in LaTeX as:

```tex
\cite{2d3d_toolkit}
```

If you use any third-party template volume or dataset with this pipeline, please cite the original source accordingly.

---

## 8. License

This project is licensed under the PolyForm Noncommercial License 1.0.0.

- Noncommercial use, including academic and research use, is permitted under the license.
- Commercial use is not permitted under this license and requires a separate commercial agreement.

See `LICENSE` and `NOTICE` for details. If you need commercial licensing, contact the maintainer at <yolandachen0313@gmail.com>.

