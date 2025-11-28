# Command Reference: MRI Enhancement Pipelines

Quick reference for the main end‑to‑end commands used in this repo.

All commands are intended to be run from the repository root (e.g., `ayush-dual-bridge/`).

---

## 1. Prepare Paired 3T / Synthetic‑1.5T Volumes

### 1.1 With MRtrix3 Pre‑processing (recommended)

Assumes each subject folder under `traning/` contains:

- `dwi.nii.gz`
- `bvecs`, `bvals`
- (optionally) `DWI_denoised_unringed_preproc_unbiased.mif`

Run:

```bash
python scripts/make_1p5t_from_dwi.py \
  --src_root traning \
  --out_root converted_1p5T \
  --use_mrtrix \
  --mrtrix_regrid_size "145,174,145" \
  --vox_mm 1.5 \
  --snr_scale 0.5 \
  --blur_sigma 1.0
```

Outputs per subject under `converted_1p5T/<subject>/`:

- `b0_3T.nii.gz`
- `low_1p5T.nii.gz`
- optional `_iso` versions if `--vox_mm` is used

### 1.2 Without MRtrix3 (direct from DWI)

If you already have clean `dwi.nii.gz` and `bvals` and do not want MRtrix preprocessing:

```bash
python scripts/make_1p5t_from_dwi.py \
  --src_root traning \
  --out_root converted_1p5T \
  --vox_mm 1.5 \
  --snr_scale 0.5 \
  --blur_sigma 1.0
  # add --no_noise if you want only resolution/blur changes without extra simulated noise
```

---

## 2. Train the ABridge Diffusion Model (Slice‑based)

### 2.1 Full Model (original config)

Config: `configs/paired_mri_presaved.yaml`  
Dataset: `converted_1p5T` via `MRIPairedSlicesDiskDataset`

```bash
python main.py \
  -c configs/paired_mri_presaved.yaml \
  --gpu_ids 0
```

Checkpoints are written under:

- `results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch/checkpoint/`

### 2.2 Smaller / Faster Model

Config: `configs/paired_mri_presaved_small.yaml`  
This uses a lighter U‑Net (fewer channels and attention layers) for faster iterations.

```bash
python main.py \
  -c configs/paired_mri_presaved_small.yaml \
  --gpu_ids 0
```

Checkpoints are written under:

- `results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch_Small/checkpoint/`

---

## 3. Inference with ABridge (Slice‑based Enhancement)

After training, enhance all subjects in `converted_1p5T`:

```bash
python scripts/batch_infer_synth_1p5T.py \
  --config configs/paired_mri_presaved.yaml \
  --ckpt  results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch/checkpoint/latest_model_XX.pth \
  --input_root converted_1p5T \
  --output_root enhanced_from_1p5T \
  --gpu_ids 0
```

Outputs per subject:

- `enhanced_from_1p5T/<subject>/enhanced_3T_from_1p5T.nii.gz`

---

## 4. Train the 3D ResUNet Baseline (Volume‑based)

Uses full 3D volumes from `converted_1p5T`.

```bash
python newModel/train_resunet3d.py \
  --data_root converted_1p5T \
  --out_root newModel_runs \
  --run_name ResUNet3D_mrtrix \
  --patch_size 64 64 64 \
  --patches_per_subject 200 \
  --batch_size 1 \
  --epochs 100 \
  --base_channels 16 \
  --gpu_ids 0
```

Adjust `--base_channels` and `--batch_size` if you hit GPU memory limits.

Checkpoints are written under:

- `newModel_runs/ResUNet3D_mrtrix/checkpoints/{last,best}.pth`

---

## 5. Inference with 3D ResUNet

Enhance all subjects in `converted_1p5T` using the trained ResUNet:

```bash
python newModel/infer_resunet3d.py \
  --data_root converted_1p5T \
  --ckpt newModel_runs/ResUNet3D_mrtrix/checkpoints/best.pth \
  --out_root enhanced_from_1p5T_resunet \
  --patch_size 64 64 64 \
  --stride 32 32 32 \
  --gpu_ids 0
```

Outputs per subject:

- `enhanced_from_1p5T_resunet/<subject>/enhanced_3T_from_1p5T_resunet.nii.gz`

---

## 6. Visualization

Use `scripts/visualize_1p5T_vs_3T.py` to compare:

- Synthetic 1.5T input (`low_1p5T`),
- Enhanced output,
- Original 3T B0 (`b0_3T`).

### 6.1 Visualize ABridge Output

```bash
python scripts/visualize_1p5T_vs_3T.py \
  --converted_root converted_1p5T \
  --enhanced_root enhanced_from_1p5T \
  --subject 100610 \
  --slice 80 \
  --save
```

This expects:

- `converted_1p5T/100610/b0_3T.nii.gz`
- `converted_1p5T/100610/low_1p5T.nii.gz` (or `_iso`)
- `enhanced_from_1p5T/100610/enhanced_3T_from_1p5T.nii.gz`

### 6.2 Visualize 3D ResUNet Output

```bash
python scripts/visualize_1p5T_vs_3T.py \
  --converted_root converted_1p5T \
  --enhanced_root enhanced_from_1p5T_resunet \
  --subject 100610 \
  --slice 80 \
  --enhanced_name enhanced_3T_from_1p5T_resunet.nii.gz \
  --save
```

This uses the `--enhanced_name` flag to point to the ResUNet output filename.

---

## 7. Notes

- Replace `100610` with any subject ID present under `converted_1p5T/`.
- You can omit `--slice` to visualize the middle axial slice.
- Use `--gpu_ids -1` in training/inference commands to force CPU (slow but useful for debugging).
