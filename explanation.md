# Explanation: Dual‑App‑Bridge MRI Enhancement

This document explains, end‑to‑end, what happens in this repo:

- How raw diffusion MRI (DWI) is turned into **paired 3T / synthetic‑1.5T volumes**.
- How those pairs are converted into **2D training slices**.
- How the **Additive Brownian Bridge (ABridge)** model is trained.
- How the trained model is used to **enhance synthetic 1.5T volumes** back toward 3T‑like quality.

If you just want a quick pipeline summary, see `mri_enhancement_pipeline.md`.  
This file goes deeper into the actual code and math.

---

## 1. Big Picture

**Goal.** Given a low‑quality MRI volume that resembles a 1.5T scan, produce a high‑quality volume that looks like a 3T scan.

**Key idea.** Instead of directly predicting a 3T image from a 1.5T image with a single forward pass, we:

1. Construct a *bridge* process that gradually transforms a clean 3T slice `x0` into a noisy / low‑quality version close to `y` (the 1.5T‑like slice).
2. Train a U‑Net to predict the noise (or other “objective”) at intermediate times `t` along this bridge.
3. At inference, start from `y` and numerically walk “backwards” along this bridge to recover a clean, 3T‑like output.

This is conceptually similar to diffusion models, but the noise process is a **Brownian bridge between two endpoints** (`x0` and `y`) instead of between `x0` and pure Gaussian noise.

---

## 2. Data Preparation: From DWI to 3T / 1.5T Volume Pairs

**Code:** `scripts/make_1p5t_from_dwi.py`

The first stage converts raw diffusion MRI per subject into a pair:

- `b0_3T.nii.gz` – a cleaned, mean B0 volume, treated as a 3T‑like **target**.
- `low_1p5T.nii.gz` – a degraded version of that B0, treated as a synthetic **1.5T‑like input**.

### 2.1 Extracting B0 from DWI

Function: `extract_b0(dwi_path, bvals_path)`

1. Load the 4D DWI volume `dwi.nii.gz` → array of shape `(H, W, D, N)` where `N` is number of volumes.
2. Read `bvals` and select indices with `b < 50` as B0 volumes.
3. Average those B0 volumes along the last axis → 3D volume `b0` of shape `(H, W, D)`.
4. Return `b0` and its affine / header.

This `b0` acts as a proxy for a 3T‑quality T2‑weighted / B0 image.

### 2.2 Brain Mask and Background Noise

Optionally, if a brain mask `nodif_brain_mask.nii.gz` exists, it is used; otherwise an **Otsu threshold** is estimated via `_otsu_mask` to distinguish brain vs background.

- Background voxels (outside brain) are used to estimate noise level.
- Foreground voxels (inside brain) define the typical signal level.

### 2.3 Simulating 1.5T from 3T

Function: `simulate_15t_from_3t(b0, brain_mask, snr_scale, blur_sigma)`

1. Clip the B0 intensities (e.g., to the 99.5th percentile) and normalize to `[0, 1]`.
2. Compute:
   - `mean_signal` inside the brain mask.
   - Current noise sigma from background (`sigma_bg`), thus current SNR.
   - Target SNR = `current_snr * snr_scale` (e.g., `0.5`).
3. Choose a Rician noise sigma so that the resulting SNR matches `target_snr`.
4. Apply:
   - A small **Gaussian blur** (`blur_sigma` in voxels) to reduce spatial resolution.
   - **Rician noise** with the chosen sigma to reduce SNR.
5. Clip to `[0, 1]`, then rescale back to the original intensity range of `b0`.

Result: `low` – a 3D 1.5T‑like version of the B0 volume, with lower SNR and slightly blurred structure.

### 2.4 Saving Pairs and Optional Resampling

For each subject directory containing `dwi.nii.gz` and `bvals`:

1. Write:
   - `b0_3T.nii.gz`
   - `low_1p5T.nii.gz`
2. Optional: if `--vox_mm` is given and MRtrix (`mrgrid`, `mrconvert`) is installed, both volumes are resampled to isotropic voxel size and saved as:
   - `b0_3T_iso.nii.gz`
   - `low_1p5T_iso.nii.gz`
3. Save an index `pairs.json` listing all subjects and paths.

The output layout is:

```text
converted_1p5T/
  <subject_id>/
    b0_3T.nii.gz
    low_1p5T.nii.gz
    [optional *_iso volumes]
  pairs.json
```

This `converted_1p5T` folder is the main input for training and inference.

---

## 3. Slice‑Level Paired Dataset

**Code:** `datasets/mri_paired.py`  
**Config:** `configs/paired_mri_presaved.yaml`

While `make_1p5t_from_dwi.py` works at **volume** level, the model is trained on **2D axial slices**.

### 3.1 MRIPairedSlicesDiskDataset

Class: `MRIPairedSlicesDiskDataset`

Configured by:

```yaml
data:
  dataset_name: 'MRI_Paired_Slices_Disk'
  dataset_type: 'mri_paired_slices_disk'
  dataset_config:
    root_dir: 'converted_1p5T'
    high_name: 'b0_3T.nii.gz'
    low_name:  'low_1p5T.nii.gz'
    image_size: 256
    channels: 3
    to_normal: True
    flip: True
```

Steps:

1. **Discover subjects** under `root_dir` with both `high_name` and `low_name`.
2. For each subject, read only the header of `b0_3T` to determine depth `D`.
3. Build a global index of slices:
   - For subject `s` with depth `D_s`, indices `0..D_s-1` are mapped to slices of that subject.
   - Global indices are contiguous across subjects.
4. At `__getitem__(i)`:
   - Identify subject `pair_idx` and slice index `k`.
   - Load the full high and low volumes for that subject.
   - Extract axial slice `k` from each.
   - Normalize each slice to `[0, 1]` via percentile‑based `_minmax_norm`.
   - Resize to `image_size × image_size` with a simple nearest‑neighbor `_resize`.
   - Optionally left‑right flip for data augmentation.
   - Stack each slice into **3 identical channels** → shape `(3, H, W)` float32.
   - If `to_normal` is `True`, map from `[0, 1]` to `[-1, 1]` and clip.
   - Convert to torch tensors.
   - Return:

     ```python
     (high_tensor, name), (low_tensor, name)
     # name ~ "<subject>_slice_XXXX"
     ```

5. Train / val / test splits are done **by subject** (80/10/10) so that slices from the same subject stay in the same split.

This gives perfectly aligned high/low 2D pairs for supervised learning.

> There is also `MRIPairedSlicesDataset`, which degrades a single 3T volume on the fly.  
> For the DWI‑based pipeline, `MRIPairedSlicesDiskDataset` is the main dataset.

---

## 4. The Additive Brownian Bridge Model (ABridge)

**Code:** `model/BrownianBridge/ABridge.py`

### 4.1 Architecture

- Base class: `nn.Module` (`ABridgeModel`).
- Core network: a 2D U‑Net `UNetModel` (from `model.BrownianBridge.base.modules`).
- Inputs:
  - `x_t` – noisy bridge state (3 channels).
  - `y` – conditioning image (3 channels, the low‑quality slice).
  - `t` – scalar timestep index.
  - `context` – typically equal to `y` when `condition_key == "concat"`.
- Channel configuration (from YAML):

  ```yaml
  model:
    BB:
      params:
        UNetParams:
          image_size: 256
          in_channels: 6   # 3 for x_t, 3 for y (concatenated)
          out_channels: 3  # objective per channel
          ...
        objective: 'noise'  # what the U‑Net predicts
        loss_type: 'l2'
  ```

### 4.2 Forward Diffusion: q_sample (Training Noise Process)

In `p_losses`, the model takes:

- `x0`  – high‑quality target slice (3T).
- `y`   – low‑quality slice (1.5T‑like).
- `t`   – random integer in `[0, T)` where `T = num_timesteps`.

The bridge defines a noisy interpolation between `x0` and `y`:

1. Let `T = num_timesteps`.
2. Compute

   ```python
   m_t = t / T
   B_t = (1 - m_t) * sqrt(m_t / (1 - m_t))
   x_t = (1 - m_t) * x0 + m_t * y + B_t * ε
   ```

   where `ε ~ N(0, I)` is standard Gaussian noise.

3. Depending on the chosen **objective**:

   - `objective == 'noise'` → target is `ε`.
   - `objective == 'grad'`  → target is `x_t - x0`.
   - `objective == 'ysubx'` → target is `y - x0`.

For `objective='noise'` (used in your config), the U‑Net is trained to predict the noise that was injected when going from the clean pair `(x0, y)` to the noisy state `x_t`.

### 4.3 Loss and Training Step

Training calls:

```python
x_t, objective = self.q_sample(x0, y, t, noise)
objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
loss = MSE(objective, objective_recon)
```

Then it reconstructs `x0_recon` using `predict_x0_from_objective`, primarily for logging and visual inspection.

The runner (`BBDMRunner.loss_fn`) handles:

- Backpropagation on this loss.
- Optional EMA updates.
- Logging of loss values.

---

## 5. Reverse Process: Sampling / Enhancement

At inference time we no longer have `x0` – that is what we want to recover.  
We only have the degraded slice `y`, and the trained model.

### 5.1 Sampling Schedule

Method: `register_schedule`

- If `skip_sample == False`:

  ```python
  self.steps = torch.arange(self.num_timesteps, 0, -1)  # T, T‑1, ..., 1
  ```

  Every integer timestep is used.

- If `skip_sample == True` and `sample_type == 'linear'`:

  ```python
  steps = torch.linspace(self.num_timesteps, 1, steps=sample_step)
  self.steps = steps.long()
  ```

  A shorter schedule with `sample_step` points (e.g., 15) is used, reducing sampling time.

### 5.2 One Reverse Step: p_sample

Given current state `x_t` and condition `y`, at schedule index `i`:

1. Set `t = self.steps[i]`.
2. Predict the objective at `(x_t, t, y)` via the U‑Net.
3. Reconstruct the estimate of the clean image `x0_recon` using `predict_x0_from_objective`.
4. If `t == 1` (final step), return `x0_recon` as the output.
5. Otherwise, perform an Euler‑like update to obtain a previous state `x_{t-1}`:

   ```python
   noise = torch.randn_like(x_t)
   x_t_minus_1 = x_t - 1 / t * objective_recon - 1 / sqrt(T) * noise
   ```

   (This is a heuristic discretization of the reverse bridge dynamics.)

So the model uses its noise prediction to *denoise and drift* toward a cleaner image at each step.

### 5.3 Full Reverse Loop: p_sample_loop / sample

Method: `p_sample_loop`:

```python
img = y
for i in range(len(self.steps)):
    img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=True)
return img
```

`sample(y)` simply calls `p_sample_loop`.  
The initial condition of the reverse process is the observed low‑quality slice `y`, and the final output after the loop is a higher‑quality, 3T‑like slice.

---

## 6. Training Loop and Runners

**Core files:**

- `main.py`
- `runners/BaseRunner.py`
- `runners/DiffusionBasedModelRunners/BBDMRunner.py`
- `runners/utils.py`
- Configs: `configs/paired_mri.yaml`, `configs/paired_mri_presaved.yaml`

### 6.1 main.py

1. Parses command line arguments (config path, GPU IDs, resume paths, etc.).
2. Loads the YAML into a nested namespace (`dict2namespace`), attaches CLI args.
3. Chooses a runner via `get_runner(config.runner, config)` – here `runner: "BBDMRunner"`.
4. Launches either:
   - Single‑GPU / CPU training (`CPU_singleGPU_launcher`), or
   - Multi‑GPU DDP training (`DDP_launcher`).

### 6.2 BaseRunner

Handles generic training machinery:

- Creates result directories, TensorBoard writers.
- Saves a copy of the config at `results/.../checkpoint/config.yaml`.
- Loads checkpoints if resuming.
- Implements generic training loop over epochs and steps.
- Handles EMA, logging, checkpoint saving.

### 6.3 BBDMRunner

Specializes `BaseRunner` for Brownian Bridge models:

- Constructs the correct model type (`ABridgeModel` in your config).
- Builds optimizers and schedulers according to `model.BB.optimizer` and `model.BB.lr_scheduler`.
- Implements `loss_fn` which:
  - Unpacks `(x, x_cond)` from the batch.
  - Calls `net(x, x_cond)` or `net.p_losses(...)` internally.
  - Returns reconstruction loss (and possibly additional terms for other model types).
- Implements `sample` and `sample_to_eval` methods for visualizing training progress on validation / test data.

---

## 7. Inference on Synthetic 1.5T Volumes

**Code:** `scripts/batch_infer_synth_1p5T.py`

Once a model is trained, you use this script to enhance each 3D `low_1p5T` volume.

Command example:

```bash
python scripts/batch_infer_synth_1p5T.py \
  --config configs/paired_mri_presaved.yaml \
  --ckpt   results/MRI_Paired_Slices_Disk/ABridge_MRI_3Ch/checkpoint/latest_model_50.pth \
  --input_root  converted_1p5T \
  --output_root enhanced_from_1p5T \
  --gpu_ids 0
```

### 7.1 What batch_infer_synth_1p5T.py Does

1. **Load config and model**
   - Read the YAML config and convert to namespace.
   - Instantiate `ABridgeModel(config.model)`.
   - Load the `state["model"]` weights from `--ckpt`.
   - Move model to CPU or GPU and set `.eval()`.

2. **Loop over subjects**
   - List all subdirectories under `--input_root` (e.g., `converted_1p5T`).
   - For each subject `sid`, locate:
     - `low_1p5T.nii.gz` or fall back to `low_1p5T_iso.nii.gz`.

3. **Enhance one volume: `enhance_volume`**
   - Load the NIfTI and get data array `data` of shape `(H, W, D)` (or `(H, W, D, 1)` → squeezed).
   - For each axial slice `k`:
     - Skip slices with almost no variance.
     - Normalize with `_minmax_norm` (1–99 percentile).
     - Resize to model `image_size × image_size`.
     - Convert to 3‑channel and optionally to `[-1, 1]`.
     - Convert to a batch tensor of shape `(1, 3, H, W)` on the chosen device.
     - Call `net.sample(...)` to get the enhanced slice.
     - Map back to `[0, 1]`, average over channels to grayscale, resize back to original `(H, W)`.
   - Stack all enhanced slices along depth to form a new 3D volume.
   - Save as `enhanced_3T_from_1p5T.nii.gz` using the original affine and header.

4. **Outputs**
   - For each subject:

     ```text
     enhanced_from_1p5T/<subject>/
       enhanced_3T_from_1p5T.nii.gz
     ```

---

## 8. Visualization

**Code:** `scripts/visualize_1p5T_vs_3T.py`

This script plots 3 images side by side for a chosen subject and slice:

1. Synthetic 1.5T input (`low_1p5T`).
2. Enhanced model output (`enhanced_3T_from_1p5T`).
3. Original 3T B0 (`b0_3T`).

Usage example:

```bash
python scripts/visualize_1p5T_vs_3T.py \
  --converted_root converted_1p5T \
  --enhanced_root  enhanced_from_1p5T \
  --subject 100610 \
  --slice 80 \
  --save
```

---

## 9. Intuition and Design Choices

- **Why a Brownian bridge?**  
  Classical diffusion models start from pure noise and end at a data sample.  
  Here, we *already have* a meaningful starting point `y` (the 1.5T‑like image). The Brownian bridge gives a principled stochastic path connecting the clean target `x0` to the observed condition `y`. Learning the reverse of this path is a natural way to turn `y` into a cleaner, 3T‑like image.

- **Why predict noise (`objective='noise'`)?**  
  Empirically, predicting the noise injected into the forward process tends to be more stable than predicting the clean image directly, and aligns with standard diffusion‑model practice.

- **Why 2D slices instead of full 3D?**  
  Training a full 3D U‑Net with diffusion‑style steps is much heavier. Using axial slices:
  - Reduces memory / compute.
  - Makes it easy to scale across many subjects.
  - Still captures most anatomical structure for B0 images.

- **Why synthetic 1.5T instead of real 1.5T / 3T pairs?**  
  Real paired acquisitions are expensive and rare. By degrading 3T scans in a controlled way, we:
  - Get perfectly aligned pairs.
  - Can tune SNR / blur to match observed 1.5T statistics.
  - Train a model that generalizes to real 1.5T inputs.

- **How to trade speed vs quality at inference?**  
  - `num_timesteps` controls the total length of the underlying bridge.
  - `skip_sample` + `sample_step` thin the reverse schedule:
    - Fewer steps → faster, but potentially lower fidelity.
    - More steps → slower, but higher quality / more stable.

---

## 10. Summary

1. **Data creation** (`make_1p5t_from_dwi.py`):  
   DWI → mean B0 volume (`b0_3T`) + simulated low‑SNR, blurred 1.5T‑like volume (`low_1p5T`) per subject.

2. **Dataset** (`MRIPairedSlicesDiskDataset`):  
   Convert paired volumes into aligned high/low 2D axial slices, normalized and augmented, for supervised training.

3. **Model** (`ABridgeModel`):  
   A conditional U‑Net trained as an **Additive Brownian Bridge** denoiser, predicting noise along a bridge between high‑quality 3T and low‑quality 1.5T images.

4. **Training** (`main.py`, `BBDMRunner`):  
   Optimizes noise‑prediction loss with EMA, logs results, and saves checkpoints + config for reproducibility.

5. **Inference** (`batch_infer_synth_1p5T.py`):  
   Uses the trained ABridge model to enhance whole 3D 1.5T‑like volumes slice‑by‑slice into 3T‑like outputs.

6. **Visualization** (`visualize_1p5T_vs_3T.py`):  
   Qualitatively compares synthetic 1.5T, model output, and original 3T slices.

Together, these components implement a complete supervised pipeline for MRI resolution / SNR enhancement using a Brownian‑bridge‑style diffusion model.

