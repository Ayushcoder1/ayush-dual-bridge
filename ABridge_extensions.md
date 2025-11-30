# ABridge Novel Extensions: Design and Implementation Notes

This document summarizes several extensions to the existing ABridge self‑supervised 1.5T→3T enhancement pipeline in this repo. All extensions are **optional**: the default configs and scripts behave exactly as before. New behaviour is enabled only via new flags or new configs.

The extensions fall into three categories:

- Data generation: smarter synthetic 1.5T creation from 3T DWI.
- Bridge process: richer Brownian‑bridge dynamics and training schedules.
- Hybrid modelling: combining ABridge with a residual refinement network.

Below, each extension is documented with: **motivation**, **where it lives**, and **how to enable it**.

---

## 1. Adaptive Subject‑Specific Degradation

**Goal.** Make the synthetic 1.5T generation depend on each subject’s image quality instead of fixed `snr_scale` / `blur_sigma`.

**Implementation.**

- File: `scripts/make_1p5t_from_dwi.py`
- New helpers (near the top of the file, alongside the existing noise/blur utilities):
  - `_estimate_tissue_contrast(b0, brain_mask)`  
    Computes a simple contrast metric inside the brain mask (e.g., robust 10th–90th percentile range, normalized).
  - `_estimate_motion_level(b0)`  
    Uses slice‑to‑slice mean absolute differences (normalized by overall intensity) as a crude motion proxy.
  - `adaptive_degradation_params(b0, brain_mask)`  
    Returns per‑subject `(adaptive_snr_scale, adaptive_blur)`:
    - `adaptive_snr_scale = 0.3 + 0.4 * (1 - tissue_contrast_clamped)`
    - `adaptive_blur = 0.5 + 1.5 * motion_level_clamped`
- Integration in `convert_subject(...)`:
  - After extracting `b0` and `brain_mask`, we decide per‑subject `snr_scale` and `blur_sigma`:
    - If `--adaptive_degradation` is **off** (default): use CLI values `args.snr_scale` and `args.blur_sigma` (exact old behaviour).
    - If `--adaptive_degradation` is **on**: compute `(snr_scale_subj, blur_sigma_subj)` via `adaptive_degradation_params` and pass those into `simulate_15t_from_3t`.

**New CLI flag.**

- `--adaptive_degradation` (default: off)  
  When enabled, `simulate_15t_from_3t` uses per‑subject SNR scaling and blur derived from `b0` instead of the fixed CLI values.

**Notes.**

- This keeps the self‑supervised labels (“synthetic 1.5T”) better matched to per‑subject quality, without changing downstream training code.

---

## 2. Physics‑Informed Degradation (k‑Space Variant)

**Goal.** Add a more realistic low‑field simulation path using simple MRI physics (k‑space low‑pass) instead of only image‑space Gaussian blur.

**Implementation.**

- File: `scripts/make_1p5t_from_dwi.py`
- New function:
  - `simulate_15t_from_3t_physics(b0, brain_mask=None, snr_scale=0.5, add_noise=True)`  
    Steps:
    1. Normalize `b0` to `[0, 1]` with percentile clipping (same as the baseline).
    2. Transform to k‑space with `np.fft.fftn` and `np.fft.fftshift`.
    3. Apply a circular low‑pass mask (cutoff radius derived from volume size) to mimic reduced high‑frequency support at lower field.
    4. Transform back with `ifftshift` + `ifftn`, take the real part.
    5. If `add_noise` is `True`, estimate background noise and mean brain signal (as in `simulate_15t_from_3t`) and choose a Rician sigma that matches `snr_scale`.
    6. Clip to `[0, 1]` and rescale to `b0`’s original dynamic range.
- Integration in `convert_subject(...)`:
  - If `--physics_degradation` is **off** (default): keep calling the existing `simulate_15t_from_3t`.
  - If `--physics_degradation` is **on**: call `simulate_15t_from_3t_physics` **instead** of the Gaussian‑blur version, using either fixed or adaptive `snr_scale` depending on `--adaptive_degradation`.

**New CLI flag.**

- `--physics_degradation` (default: off)  
  Switches the Python degradation step from image‑space blur + noise to k‑space low‑pass + noise.

**Notes.**

- MRtrix‑based resampling (`--use_mrtrix`, `--vox_mm`, `--mrtrix_regrid_size`) remains unchanged and can be combined with either degradation path.

---

## 3. Multi‑Scale Brownian Bridge

**Goal.** Let the Brownian bridge operate jointly at coarse and fine spatial scales, instead of a single‑scale `q_sample`.

**Implementation.**

- File: `model/BrownianBridge/ABridge.py`
- Extensions to `ABridgeModel`:
  - New config field (optional) in `model.BB.params`:
    - `bridge_variant: 'single' | 'multiscale'`  
      Default is `'single'` when missing (current behaviour).
  - New attributes:
    - `self.bridge_variant` – read from config, default `'single'`.
    - `self.fusion_conv` – a simple 1×1 conv (created only when `bridge_variant == 'multiscale'`) that fuses low‑ and high‑frequency components.
  - New methods:
    - `_downsample(x)` / `_upsample(x, size)` – simple average pooling / bilinear interpolation helpers.
    - `q_sample_multiscale(self, x0, y, t, noise=None)`:
      - Compute the original single‑scale bridge `x_t_high`.
      - Downsample `x0`, `y`, and `noise`, apply the same Brownian bridge formula to get `x_t_low`.
      - Upsample `x_t_low` to the original resolution.
      - Fuse `x_t_low_up` and `x_t_high` via `attention_fusion` (implemented as a small conv‑based fusion).
      - Return `(x_t_fused, objective)` with the same objective definition as in the single‑scale case.
    - `attention_fusion(self, x_low_up, x_high)`:
      - Concatenate along channels and apply `self.fusion_conv`, producing a fused `x_t`.
- Behaviour of `q_sample`:
  - If `bridge_variant == 'single'`: behaves exactly as before.
  - If `bridge_variant == 'multiscale'`: internally delegates to `q_sample_multiscale`.
- All other methods (`p_losses`, `q_sample_loop`, `p_sample_loop`, `sample`) operate unchanged, but they now use the multi‑scale bridge when enabled.

**How to enable.**

- In a config (e.g. a copy of `configs/paired_mri_presaved.yaml`), under `model.BB.params`, add:

  ```yaml
  bridge_variant: 'multiscale'
  ```

---

## 4. Progressive Bridge Schedule (Curriculum)

**Goal.** Start training with “easy” bridges (fewer timesteps) and gradually increase the bridge length, i.e. a curriculum over diffusion timesteps.

**Implementation.**

- File: `model/BrownianBridge/ABridge.py`
  - New attribute:
    - `self.max_training_timestep` (initialized to `self.num_timesteps`).
  - New method:
    - `set_max_training_timestep(self, max_t)` – clamps `max_t` into `[1, num_timesteps]` and stores it.
  - `forward(...)` now samples `t` in `[0, max_training_timestep)` instead of `[0, num_timesteps)`, preserving old behaviour when `max_training_timestep == num_timesteps`.

- File: `runners/DiffusionBasedModelRunners/BBDMRunner.py`
  - New optional config field in `model.BB.params`:
    - `progressive_training: bool = False` (treated as `False` when missing).
  - In `loss_fn(...)`, before calling `net(x, x_cond)`:
    - If `progressive_training` is enabled and the model implements `set_max_training_timestep`, compute:

      ```python
      progress = epoch / max(1, self.config.training.n_epochs - 1)
      current_T = int(self.config.model.BB.params.num_timesteps * (0.3 + 0.7 * progress))
      ```

    - Call `net.set_max_training_timestep(current_T)` (via `net.module` if using DDP).

**How to enable.**

- In a config, under `model.BB.params`, add:

  ```yaml
  progressive_training: True
  ```

  The effective maximum timestep during training will then grow from about `0.3 * num_timesteps` at epoch 0 to `num_timesteps` at the final epoch.

---

## 5. Hybrid Diffusion + Residual Refinement (ABridgeHybrid)

**Goal.** Combine ABridge’s stochastic bridge (good for coarse enhancement / uncertainty) with a lightweight residual CNN for fine detail, inspired by the residual 3D U‑Net in `new_enhancement_approach.md` (adapted here to 2D slice‑wise training).

**Implementation.**

- File: `model/BrownianBridge/ABridge.py`
  - New small residual head:
    - `ResidualRefinementNet(in_channels, out_channels)` – a shallow 2D residual CNN (few conv+ReLU blocks) that predicts a residual map.
  - New model:
    - `class ABridgeHybridModel(ABridgeModel)`:
      - Inherits all behaviour from `ABridgeModel`.
      - Adds:
        - `self.hybrid_loss_weight` (optional `model.BB.params.hybrid_loss_weight`, default e.g. `0.5`).
        - `self.refine_net = ResidualRefinementNet(in_channels=2 * self.channels, out_channels=self.channels)` where `channels` is the number of image channels (e.g. 3).
      - Overrides `get_parameters` to include both `denoise_fn` and `refine_net`.
      - Overrides `p_losses(...)`:
        1. Calls `super().p_losses(...)` to compute the standard Brownian‑bridge loss and `x0_recon`.
        2. Builds refinement input: `ref_input = torch.cat([y, x0_recon], dim=1)`.
        3. Computes `delta = self.refine_net(ref_input)` and `x0_hybrid = x0_recon + delta`.
        4. Computes an additional supervised loss, e.g. `hybrid_loss = L1(x0_hybrid, x0)`.
        5. Returns `total_loss = base_loss + hybrid_loss_weight * hybrid_loss` and a log dict that also includes `x0_hybrid` and `hybrid_loss`.

- File: `runners/DiffusionBasedModelRunners/BBDMRunner.py`
  - New optional import and model_type handling:
    - Try to import `ABridgeHybridModel` from `model.BrownianBridge.ABridge`.
    - In `initialize_model`, add a branch:

      ```python
      elif config.model.model_type == "ABridgeHybrid":
          bbdmnet = ABridgeHybridModel(config.model).to(config.training.device[0])
      ```

**How to enable.**

- Create a new config (e.g. `configs/paired_mri_presaved_hybrid.yaml`) that is a copy of `configs/paired_mri_presaved.yaml` with:

  ```yaml
  model:
    model_name: "ABridge_MRI_3Ch_Hybrid"
    model_type: "ABridgeHybrid"
    ...
    BB:
      ...
      params:
        ...
        hybrid_loss_weight: 0.5
  ```

  Training / inference commands remain the same, just pointing to the new config.

---

## 6. Cross‑Subject Conditioning (Scaffolding)

**Goal.** Allow ABridge to leverage information from similar subjects (beyond a single conditioning slice) by injecting subject‑level embeddings into the model.

**Status.** The codebase now contains scaffolding for subject embeddings; wiring it fully into training will require additional design choices about similarity metrics and dataset metadata. This section documents the intended direction.

**Implementation scaffolding.**

- File: `model/BrownianBridge/ABridge.py`
  - Optional fields in `model.BB.params`:
    - `use_subject_context: bool = False`
    - `subject_embed_dim: int = 16` (example default)
  - When `use_subject_context` is `True`:
    - `ABridgeModel` constructs an `nn.Embedding` table `self.subject_embedding` with a configurable max number of subjects.
    - A method `set_subject_indices(self, indices: torch.Tensor)` stores the current batch’s subject indices on the module.
    - During `forward`, if subject indices and `subject_embedding` are present, it:
      - Looks up per‑subject embeddings,  
        reshapes them to `(B, embed_dim, 1, 1)`,  
        and optionally concatenates them with the conditioning image in an internal helper (e.g. via an extra `attention_fusion`‑style conv).
- File: `runners/DiffusionBasedModelRunners/BBDMRunner.py`
  - A future extension (not fully wired yet) can:
    - Parse subject IDs from `x_name` (e.g. the prefix before `_slice_` coming from `MRIPairedSlicesDiskDataset`).
    - Maintain a mapping from subject string to integer index.
    - Before calling `net(x, x_cond)`, if `use_subject_context` is enabled and the model exposes `set_subject_indices`, call it with the batch’s subject indices (handling the DDP `.module` case).

**How to use / extend.**

- At present, this functionality is intentionally not enabled by default. To experiment:
  1. Add `use_subject_context: True` and `subject_embed_dim` under `model.BB.params` in a dedicated config.
  2. Implement the simple mapping from `x_name` to subject indices in `BBDMRunner.loss_fn` and call `set_subject_indices` as described above.
  3. Optionally, extend `ABridgeModel` to fuse subject embeddings into the UNet’s context more aggressively (e.g. via additional convs or spatial transformers).

---

## 7. Implementation Priority / Roadmap

For experiments on this repo, a recommended order is:

1. **Adaptive subject‑specific degradation** (`--adaptive_degradation`).
2. **Progressive bridge schedule** (`progressive_training: True`).
3. **Multi‑scale Brownian bridge** (`bridge_variant: 'multiscale'`).
4. **Hybrid diffusion + residual** (`model_type: ABridgeHybrid`).
5. **Physics‑informed degradation** (`--physics_degradation`).
6. **Cross‑subject conditioning** (enable once you’re ready to define subject similarity and embeddings).

All extensions are designed so you can turn them on or off independently, compare against the original ABridge configuration, and incrementally build a more powerful 1.5T→3T enhancement pipeline.

