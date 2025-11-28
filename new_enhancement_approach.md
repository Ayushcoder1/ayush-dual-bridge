# New MRI Enhancement Approach: Residual 3D U‑Net Baseline

This document proposes an alternative to the current Brownian‑bridge diffusion model for enhancing synthetic 1.5T MRI images to 3T‑like quality. The goal is a **simpler, more direct, and faster** supervised baseline that can serve either as a replacement or as a strong reference point for the existing ABridge model.

The design reuses your existing data generation pipeline (`make_1p5t_from_dwi.py`) but changes:
- how the data are fed to the model (3D patches instead of 2D slices), and
- how the model learns the mapping (direct residual regression instead of iterative diffusion sampling).

---

## 1. Motivation

The current ABridge / Brownian‑bridge diffusion model:

- Operates slice‑wise (2D) with limited 3D context.
- Requires many sampling steps (hundreds or thousands) per slice at inference time.
- Can be hard to tune (bridge schedule, objective, sampling parameters).

If your main objective is **“take low_1p5T volumes and make them look like 3T B0”**, a well‑designed supervised CNN can often:

- Provide more predictable improvements.
- Be easier to debug (one forward pass).
- Run much faster at inference.

The alternative below is a **Residual 3D U‑Net** trained directly on paired 3D volumes `(low_1p5T, b0_3T)`.

---

## 2. High‑Level Overview

**Inputs per subject**

- High‑quality 3T‑like volume: `b0_3T.nii.gz`
- Synthetic 1.5T‑like volume: `low_1p5T.nii.gz`

**Model**

- A **3D U‑Net** that takes the low‑quality volume (or patch) and predicts a **residual** that, added back to the low‑quality input, approximates the high‑quality volume:

  ```text
  output ≈ low_1p5T + f_theta(low_1p5T)
  ```

**Loss**

- Combination of:
  - L1 loss (voxel‑wise fidelity),
  - SSIM loss (structural similarity),
  - Gradient loss (sharpness and edge preservation).

**Training**

- Patch‑based 3D training for memory efficiency (e.g., 64×64×64).
- Random cropping, flipping, and optional small rotations for augmentation.

**Inference**

- Predict on overlapping 3D patches over the whole `low_1p5T` volume.
- Blend overlapping predictions (e.g., average).
- Save the enhanced volume with original affine/header as `enhanced_3T_from_1p5T_resunet.nii.gz`.

---

## 3. Data Pipeline for the New Model

This approach keeps your DWI → (b0_3T, low_1p5T) pipeline unchanged and builds a new 3D dataset on top of it.

### 3.1 Preprocessing

For each subject in `converted_1p5T`:

1. Load `b0_3T` and `low_1p5T` (or their `_iso` versions if you standardize voxel size).
2. Ensure they share the same shape `(H, W, D)` and affine (your generation script already guarantees alignment if no further transforms are applied).
3. Apply global intensity normalization:
   - Compute a robust range (e.g., 1st–99th percentile) from `b0_3T`.
   - Map both `b0_3T` and `low_1p5T` to `[0, 1]` using that range.
4. Optionally apply bias‑field correction or simple high‑pass filtering to reduce coil‑specific intensity ramps (this can also be done as a separate pre‑processing step outside the training code).

### 3.2 Patch‑Based 3D Dataset

Define a new dataset, conceptually (names are suggestions):

- File: `datasets/mri_paired_3d.py`
- Class: `MRIPairedVolumePatchDataset`

Responsibilities:

1. **Indexing**
   - For each subject, read the normalized `b0_3T` and `low_1p5T`.
   - Compute how many random patches per subject per epoch you want (e.g., 100–200).
   - Store subject‑level metadata and sample patches on the fly in `__getitem__`.

2. **Patch sampling**
   - Patch size: e.g., `P×P×P = 64×64×64` or `96×96×64` depending on GPU memory.
   - Randomly choose a valid center so that the patch is fully contained inside the volume.
   - Extract corresponding sub‑volumes from `low_1p5T` and `b0_3T`.

3. **Augmentations**
   - Random flips along X/Y/Z axes.
   - Optional 90° rotations in axial/coronal planes.
   - Optional small intensity jitter to improve robustness.

4. **Outputs**

   ```python
   # Torch tensors of shape (1, P, P, P) – single channel
   low_patch  # from low_1p5T
   high_patch # from b0_3T
   ```

You can plug this into a standard PyTorch `DataLoader` with `batch_size > 1` for efficient GPU training.

---

## 4. Model Architecture: Residual 3D U‑Net

The model is a 3D U‑Net with a residual connection from input to output.

### 4.1 Basic Structure

- Input: `x_low ∈ R^{B×1×P×P×P}`.
- Output: residual `r = f_theta(x_low)` with same shape.
- Final prediction: `x_pred = x_low + r`.

Standard 3D U‑Net layout:

1. **Encoder**
   - Several levels (e.g., 4) with:
     - 3D convolution → normalization (GroupNorm/InstanceNorm) → LeakyReLU.
     - Downsampling by stride‑2 convolution or max‑pool.
   - Feature channel progression, e.g.:
     - 32 → 64 → 128 → 256 → 512

2. **Bottleneck**
   - One or two 3D conv blocks at the deepest resolution.

3. **Decoder**
   - Transposed convolutions (or upsample + conv) to upscale back.
   - Skip connections from encoder to decoder at matching resolutions.
   - Concatenate encoder features with upsampled decoder features.

4. **Output layer**
   - 3D convolution mapping the last decoder feature map to 1 channel.
   - No activation or a very gentle one (e.g., `tanh` then rescale) depending on your normalization.

### 4.2 Residual Learning

Instead of predicting `x_pred` directly, predict:

```text
r = f_theta(x_low)
x_pred = x_low + r
```

Benefits:

- Helps the network focus on structure (edges, small details, contrast) that differs between 1.5T and 3T, instead of relearning the entire anatomy.
- Usually aids optimization, especially when the mapping is “small but important”.

### 4.3 Loss Function

Let `x_high` be the ground‑truth high‑quality patch (normalized), and `x_pred` the model’s predicted high‑quality patch.

Proposed loss:

1. **L1 loss**

   ```text
   L1 = mean(|x_pred − x_high|)
   ```

   Encourages voxel‑wise fidelity and robust to outliers.

2. **SSIM loss (3D)**

   - Compute 3D SSIM over patches (or slice‑wise SSIM averaged over axes):

   ```text
   L_ssim = 1 − SSIM_3D(x_pred, x_high)
   ```

   Encourages structural similarity and contrast preservation.

3. **Gradient loss**

   - Approximate spatial gradients with finite differences along each axis:

   ```text
   ∇x_pred, ∇x_high
   L_grad = mean(|∇x_pred − ∇x_high|)
   ```

   Encourages sharper edges and reduces overly smooth reconstructions.

Total loss:

```text
L = λ1 * L1 + λ2 * L_ssim + λ3 * L_grad
```

Typical weights:
- `λ1 = 1.0`
- `λ2 = 0.5`
- `λ3 = 0.1`

You can tune these based on visual and numerical performance.

---

## 5. Training Setup

### 5.1 Configuration Sketch

You can either:
- integrate this into the existing runner system as a new `runner` (e.g., `ResUNet3DRunner`), or
- write a standalone PyTorch training script.

A YAML configuration could look like:

```yaml
runner: "ResUNet3DRunner"

data:
  dataset_name: "MRI_Paired_Volumes"
  dataset_type: "mri_paired_volume_patches"
  dataset_config:
    root_dir: "converted_1p5T"
    patch_size: [64, 64, 64]
    patches_per_subject: 200
    to_normal: true
  train:
    batch_size: 2
    shuffle: true
  val:
    batch_size: 2
    shuffle: false

model:
  model_name: "ResUNet3D"
  model_type: "ResUNet3D"
  in_channels: 1
  out_channels: 1
  base_channels: 32

training:
  n_epochs: 100
  n_steps: 100000
  save_interval: 1000
  validation_interval: 500
  accumulate_grad_batches: 1

optimizer:
  name: "Adam"
  lr: 1e-4
  weight_decay: 0.0

loss:
  l1_weight: 1.0
  ssim_weight: 0.5
  grad_weight: 0.1
```

### 5.2 Practical Notes

- **Batch size** will be limited by GPU memory; even `batch_size=1` can be okay with enough patch sampling.
- **Normalization** must be consistent between training and inference (save normalization statistics).
- **Validation** should use held‑out subjects to avoid overfitting to anatomy of specific individuals.

---

## 6. Inference Pipeline

Given a trained model `ResUNet3D` and a synthetic 1.5T volume `low_1p5T` for a subject:

1. Load `low_1p5T` (or its isotropic version), apply the same normalization used for training.
2. Extract overlapping patches covering the full volume:
   - Patch size same as training (e.g., 64×64×64).
   - Stride smaller than patch size (e.g., 32) to ensure overlap.
3. For each patch:
   - Run model to get residual: `r = f_theta(patch)`.
   - Compute `patch_pred = patch + r`.
4. Aggregate patch predictions into a full volume:
   - Maintain a weight volume for averaging overlapping predictions.
   - Sum predictions and divide by weights at the end.
5. Undo normalization to restore original intensity scale.
6. Save the enhanced volume with the original affine/header as:

   ```text
   enhanced_3T_from_1p5T_resunet.nii.gz
   ```

This gives a **single‑pass, deterministic** enhanced volume for each subject with no diffusion sampling loop.

---

## 7. Evaluation

For subjects where you have both `b0_3T` (target) and `low_1p5T` (input):

1. Quantitative metrics:
   - **PSNR** between `b0_3T` and enhanced output.
   - **SSIM** (3D or slice‑wise averaged).
   - Optional: **HFEN** (High‑Frequency Error Norm) to quantify sharpness.
2. Qualitative:
   - Use the existing `visualize_1p5T_vs_3T.py` (adapted to load the new enhanced volume file).
   - Radiologist review focusing on:
     - Preservation of small structures.
     - Avoidance of hallucinations or unrealistic anatomy.
     - Noise texture and contrast.

You can also directly compare:
- ABridge output vs ResUNet3D output vs original 3T B0 side‑by‑side.

---

## 8. Extensions and Variants

Once the residual 3D U‑Net baseline is in place, you can extend it:

1. **Multi‑contrast input**
   - If additional contrasts are available (e.g., T1, T2, FLAIR), feed them as extra channels alongside `low_1p5T`.

2. **2.5D model**
   - If 3D convs are too heavy, use 2D U‑Net with multiple adjacent slices as input channels (2.5D).

3. **Perceptual loss**
   - Add a 2D VGG‑based perceptual loss on axial/coronal slices to better capture perceptual quality (trade‑off with domain mismatch).

4. **Hybrid with diffusion**
   - Use the 3D ResUNet as a **fast baseline** and then run a few refinement steps with the diffusion model on top (e.g., using ResUNet output as the starting point `y` for ABridge).

---

## 9. Summary of the New Approach

- Keep the DWI → (b0_3T, low_1p5T) pipeline you already have.
- Replace the complex Brownian‑bridge sampling with a **direct residual 3D U‑Net** trained on 3D patches.
- Use a multi‑term loss (L1 + SSIM + gradient) to balance fidelity, structural similarity, and sharpness.
- At inference, slide the 3D model over the full `low_1p5T` volume to obtain a fast, deterministic, and interpretable enhancement.

This approach gives you a strong, conceptually simple baseline that is easier to tune and reason about than the current diffusion‑based system. It also provides a clean reference point for measuring how much additional benefit (if any) more complicated models like ABridge actually provide.

