# MRI Enhancement Pipeline: Supervised 1.5T→3T Translation

## Overview
This document outlines a fully supervised approach using the Dual-App-Bridge diffusion framework to enhance low-quality 1.5T MRI scans into high-quality 3T–style images. We synthetically degrade true 3T volumes to generate perfect training pairs, then train a direct mapping model.

---

## 1. Synthetic 1.5T Generation

1. **Intensity Down-Scaling**  
   - Apply a histogram or curve transformation to match 1.5T dynamic range.
2. **Spatial Blurring**  
   - Convolve with a point-spread function (e.g., Gaussian kernel) reflecting 1.5T resolution.
3. **Noise Injection**  
   - Add Rician or Gaussian noise at levels measured from real 1.5T samples.
4. **Voxel Down-/Up‑Sampling**  
   - Down-sample to 1.5T voxel size (e.g., 1.3 mm³), then resample back to the model’s grid (e.g., 1 mm³).

*Result:* For each true 3T volume `X_high`, produce a paired degraded volume `X_low`.

---

## 2. Paired Dataset Setup

- **Custom PyTorch `Dataset`**  
  - On-the-fly: load 3T scan → apply the synthetic degradation pipeline → return `(X_low, X_high)` pair.

- **Configuration (`configs/paired_mri.yaml`)**
  ```yaml
  dataset:
    type: paired_image
    path_high: data/3T/
    path_low: same_folder_or_generate_on_fly
  model:
    input_channels: 1        # Single-channel (grayscale) 3D volumes
    output_channels: 1
    dims: 3
  training:
    loss: L2                # Supervised mean-squared error
    batch_size: 2           # Adjust to GPU memory
    timesteps: 1000         # Diffusion steps
  ```

---

## 3. Model Training with Dual-App-Bridge

1. **Forward SDE Noise**  
   - Add Brownian noise to the low-quality input `X_low` at varying noise levels.
2. **Reverse Denoising Network**  
   - Train to reconstruct `X_high` at each timestep using L₂ loss.
3. **Optional Auxiliary Losses**  
   - Perceptual (feature-based) or SSIM to preserve structural details.

**Launch Command:**
```bash
conda activate dual-bridge
python main.py --config configs/paired_mri.yaml
```

---

## 4. Inference on Real 1.5T Scans

```bash
python main.py \
  --mode sample \
  --ckpt checkpoints/best_paired_mri.ckpt \
  --input_volume path/to/real_1.5T.nii.gz \
  --output_dir outputs/3T_enhanced/
```

- The sampler applies the learned reverse diffusion to produce a 3T–style estimate.
- Post-process with bias-field correction or intensity normalization as needed.

---

## 5. Evaluation

- **Quantitative Metrics:** PSNR, SSIM, HFEN against held-out true 3T volumes.
- **Qualitative Review:** Radiologist visual assessment and difference maps.

---

## 6. Next Steps

- Fine-tune on small true 1.5T↔3T paired subset if available.
- Explore multi-contrast or multi-modal enhancements (e.g., T1↔T2).  
- Optimize diffusion schedule and network capacity for volumetric data.

