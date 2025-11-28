# Self-Supervised 1.5T → 3T MRI Enhancement with Dual-Bridge

## 0. Big Picture

Goal: learn a **1.5T → 3T enhancement model** using only existing **3T DWI** data.  
No real 1.5T acquisitions or manual labels are required.

We achieve this by:

- Extracting **3T B0** volumes from each subject’s DWI.
- Synthesizing realistic **1.5T-like** volumes from those B0s (lower SNR, blur, subject-specific brain mask).
- Training the **ABridge Brownian-bridge model** on these synthetic pairs.
- Applying the trained model to **real 1.5T** MRIs.

This is “self-supervised” in the sense that:

- The supervision signal is generated **from the 3T data itself** (no external labels).
- The diffusion / Brownian-bridge objective is a **denoising-style self-supervised loss**.

Everything is implemented with:

- `scripts/make_1p5t_from_dwi.py`
- `datasets/mri_paired.py`
- `configs/paired_mri_presaved.yaml`
- `runners/DiffusionBasedModelRunners/BBDMRunner.py`
- `model/BrownianBridge/ABridge.py`
- `scripts/infer_real_15T.py`

For quick commands, also see `COMMANDS.md`.

---

## 1. Data Assumptions on the Remote 3T Server

On the remote server you are given 3T diffusion MRI data with the following layout:

- Root directory: `SRC_ROOT/`
  - `SUBJECT_ID_1/`
    - `dwi.nii.gz`
    - `bvals`
    - `bvecs`
    - `nodif_brain_mask.nii.gz`
  - `SUBJECT_ID_2/`
    - `dwi.nii.gz`
    - `bvals`
    - `bvecs`
    - `nodif_brain_mask.nii.gz`
  - …

Each subject folder is named by its numeric ID.  
This matches what `scripts/make_1p5t_from_dwi.py` expects in the **non‑MRtrix** mode:

- Requires: `dwi.nii.gz`, `bvals`
- Optionally uses: `nodif_brain_mask.nii.gz` if present

> If you have FSL-style `dwi.bval` / `dwi.bvec` instead, the script also detects them automatically.

---

## 2. Step 1 – Create Synthetic 1.5T / 3T Pairs (Self-Supervised Labels)

We turn each subject’s DWI into a pair:

- **High-quality target (proxy 3T)**: `b0_3T.nii.gz`
- **Low-quality input (synthetic 1.5T)**: `low_1p5T.nii.gz`

This is done by `scripts/make_1p5t_from_dwi.py`.

### 2.1 What the script does

For each `SUBJECT_ID`:

1. **Extract mean B0** from 4D DWI
   - Uses `bvals` to find low‑b (≈0) volumes.
   - Averages them: `b0 ∈ R^{H×W×D}`.
2. **Estimate SNR per subject**
   - Uses `nodif_brain_mask.nii.gz` if available; otherwise an internal Otsu mask.
   - Estimates background noise σ and mean brain signal μ.
   - Computes current SNR = μ / σ.
3. **Simulate 1.5T from 3T**
   - Normalizes B0 to [0,1].
   - Applies **Gaussian blur** with `blur_sigma` (in voxels).
   - Adds **Rician noise** with σ chosen so that SNR is scaled by a factor `snr_scale` (e.g. 0.5 ≈ 1.5T).
   - Scales back to the original intensity range.
4. **(Optional) Isotropic resampling**
   - If `--vox_mm` is provided and MRtrix is installed, regrids both `b0_3T` and `low_1p5T` to isotropic voxels.

Outputs per subject into `OUT_ROOT/SUBJECT_ID/`:

- `b0_3T.nii.gz`       – high-quality target (3T B0 proxy)
- `low_1p5T.nii.gz`    – synthetic 1.5T-like input
- optionally `_iso` versions if `--vox_mm` is used

An index file `OUT_ROOT/pairs.json` is also written.

### 2.2 Example command on the remote server

From the repo root (or after copying `scripts/` to the server):

```bash
python scripts/make_1p5t_from_dwi.py \
  --src_root /path/to/SRC_ROOT \
  --out_root /path/to/converted_1p5T \
  --vox_mm 1.5 \
  --snr_scale 0.5 \
  --blur_sigma 1.0
```

Notes:

- This uses the **existing `nodif_brain_mask.nii.gz`** in each subject folder when available, making the SNR estimate and noise simulation more realistic.
- If you want MRtrix-based preprocessing (eddy, bias correction, consistent grid), add `--use_mrtrix` and `--mrtrix_regrid_size "X,Y,Z"` as described in `COMMANDS.md`.

Once finished you have a **fully synthetic paired dataset** built only from 3T data:

- Input domain: `low_1p5T` (simulated 1.5T)
- Target domain: `b0_3T` (true 3T B0)

---

## 3. Step 2 – Slice-Based Paired Dataset for ABridge

On your training machine (or if you mount the remote path), point the config to `converted_1p5T`.

### 3.1 Dataset class

`configs/paired_mri_presaved.yaml` uses:

- `data.dataset_type: 'mri_paired_slices_disk'`
- Implementation: `datasets/mri_paired.py:MRIPairedSlicesDiskDataset`

This dataset:

- Scans `root_dir` = `converted_1p5T/`.
- For each subject folder with:
  - `b0_3T.nii.gz`
  - `low_1p5T.nii.gz`
- Loads both 3D volumes (optionally into memory).
- Iterates over **axial slices**, normalizes them, resizes to `image_size × image_size` (e.g., 256×256).
- Returns training pairs:

```python
(high_slice, name), (low_slice, name)
```

where:

- `high_slice` is a 3-channel tensor from `b0_3T`.
- `low_slice` is the aligned 3-channel tensor from `low_1p5T`.

Train / val / test splits are done at **subject level** (approx. 80/10/10).

### 3.2 Config knob

In `configs/paired_mri_presaved.yaml`:

- Set:

```yaml
data:
  dataset_config:
    root_dir: 'converted_1p5T'   # update to your (local or mounted) path
```

- You can choose `high_name` / `low_name` if you used `_iso` versions:

```yaml
    high_name: 'b0_3T_iso.nii.gz'
    low_name: 'low_1p5T_iso.nii.gz'
```

---

## 4. Step 3 – Self-Supervised Brownian-Bridge Training (ABridge)

The core model is `ABridge` (a Brownian-bridge diffusion model) trained via `BBDMRunner`.

### 4.1 Model and runner

From `configs/paired_mri_presaved.yaml`:

- `runner: "BBDMRunner"`
- `model.model_type: "ABridge"`

At training time, `BBDMRunner`:

1. Builds the dataset using `get_dataset(self.config.data)`, which yields batches of:

   ```python
   (x_high, name), (x_low, name)
   ```

2. Treats `x_low` as the **conditioning image** (synthetic 1.5T).
3. Treats `x_high` as the **target** 3T slice.
4. Optimizes the Brownian-bridge diffusion **noise prediction loss** between the bridge states.

This is a self-supervised denoising-style objective: the model learns to reverse a noisy, time-indexed process between low- and high-quality images using only the image data, not any external labels.

### 4.2 Training command

From the repo root, after setting `root_dir` correctly:

```bash
python main.py \
  -c configs/paired_mri_presaved.yaml \
  --gpu_ids 0
```

Key points:

- `training.n_steps` / `training.n_epochs` in the config control total training.
- `model.BB.params.num_timesteps` and `sample_step` control diffusion / sampling depth.
- Checkpoints go under something like:
  - `results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch/checkpoint/`

See `COMMANDS.md` for a “small” config version (`paired_mri_presaved_small.yaml`) if you want faster iterations.

---

## 5. Step 4 – Inference on Real 1.5T MRI

Once ABridge is trained on synthetic pairs, you can apply it to **real 1.5T** volumes (e.g., from a scanner or a separate dataset).

Use `scripts/infer_real_15T.py`, which:

- Loads the trained `ABridge` checkpoint.
- Reads a real 1.5T NIfTI volume.
- Normalizes and resizes each slice to `image_size` from the config.
- Runs `net.sample(y_cond)` slice-by-slice to get the 3T-like output.
- Resamples back to the original in-plane size and reassembles a 3D volume.
- Saves:
  - `enhanced.nii.gz` – enhanced 3T-like volume.
  - PNGs of slices for quick inspection.

Example:

```bash
python scripts/infer_real_15T.py \
  --config configs/paired_mri_presaved.yaml \
  --ckpt results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch/checkpoint/latest_model_XX.pth \
  --input /path/to/real_1p5T.nii.gz \
  --output_dir outputs/real15T_infer \
  --gpu_ids 0
```

Outputs:

- `outputs/real15T_infer/enhanced.nii.gz`
- `outputs/real15T_infer/png/*`

---

## 6. How This Satisfies “Self-Supervised” and “Novel”

**Self-supervised aspects**

- No real 1.5T–3T pairs or manual labels are required.
- The training targets (3T B0 volumes) come directly from the DWI.
- The input (1.5T-like) volumes are generated through a principled simulation based on each subject’s SNR and brain mask.
- The ABridge objective is a **denoising noise-prediction loss** on a Brownian bridge, which is a standard form of self-supervised generative modeling.

**Novelty points**

- **Physically informed low-field simulation**:
  - Uses subject-specific brain masks (`nodif_brain_mask.nii.gz` or MRtrix `dwi2mask`).
  - Estimates per-subject noise level from background to match a desired SNR ratio (3T→1.5T).
  - Adds Rician noise and blur instead of generic Gaussian noise.
- **Brownian-bridge conditional diffusion**:
  - Rather than a simple supervised regression network, ABridge learns a **continuous stochastic bridge** between low- and high-field images.
  - Sampling can trade off diversity vs. fidelity (via steps, eta, etc.).
- **Flexible deployment**:
  - The same trained model can enhance **synthetic** and **real** 1.5T scans.
  - Additional self-supervised pretext tasks (e.g., slice-wise inpainting using `custom_inpainting` logic adapted to MRI) can be added as pretraining if desired.

---

## 7. Minimal End-to-End Checklist

1. **On the remote 3T DWI server**
   - Ensure data layout: `SRC_ROOT/SUBJECT_ID/{dwi.nii.gz, bvals, bvecs, nodif_brain_mask.nii.gz}`.
   - Run:
     ```bash
     python scripts/make_1p5t_from_dwi.py \
       --src_root /path/to/SRC_ROOT \
       --out_root /path/to/converted_1p5T \
       --vox_mm 1.5 \
       --snr_scale 0.5 \
       --blur_sigma 1.0
     ```
2. **On the training machine**
   - Make `converted_1p5T` available (copy or mount).
   - Set `data.dataset_config.root_dir` in `configs/paired_mri_presaved.yaml`.
   - Train:
     ```bash
     python main.py \
       -c configs/paired_mri_presaved.yaml \
       --gpu_ids 0
     ```
3. **For real 1.5T inference**
   - Choose a trained checkpoint.
   - Run:
     ```bash
     python scripts/infer_real_15T.py \
       --config configs/paired_mri_presaved.yaml \
       --ckpt <path_to_checkpoint> \
       --input /path/to/real_1p5T.nii.gz \
       --output_dir outputs/real15T_infer \
       --gpu_ids 0
     ```

This completes a self-supervised, diffusion-based 1.5T → 3T enhancement pipeline built entirely on the `dual-app-bridge` repo.

