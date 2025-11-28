# Execution Guide: MRI Enhancement Pipeline (Dual‑App‑Bridge)

This guide explains environment setup, data layout, configs, and run commands to train and use the synthetic 1.5T → 3T enhancement pipeline on your Subject‑A scan.


## 1) Environment

- Create and activate the conda env defined in `environment.yml`:
  - `conda env create -f environment.yml`
  - `conda activate dual-bridge`
- Install PyTorch matching your CUDA version (example for CUDA 11.6):
  - `pip install torch==1.12.1+cu116 torchvision==0.13.1+cu116 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu116`
- Install nibabel for NIfTI I/O:
  - `pip install nibabel`

Notes
- CPU is supported for a quick smoke test; for training, a GPU is recommended.


## 2) Data Layout

Place your 3T subject volume here:
- `subject-A/data.nii.gz`

The loader splits axial slices 80/10/10 into train/val/test. If your file is named differently, update `configs/paired_mri.yaml` → `data.dataset_config.volume_path`.


## 3) Quick Smoke Test (CPU)

Run a short check to validate I/O and the training loop:
- `python main.py --config configs/paired_mri.yaml --train --sample_at_start --gpu_ids -1 --max_steps 10`

Artifacts will be written under `results/MRI_Paired_Slices/ABridge_MRI_3Ch/...`.


## 4) Full Training (GPU)

- Single GPU (ID 0):
  - `python main.py --config configs/paired_mri.yaml --train --sample_at_start --save_top --gpu_ids 0`
- Multi‑GPU (DDP, e.g., 0 and 1):
  - `python main.py --config configs/paired_mri.yaml --train --gpu_ids 0,1`

During training, periodic samples and checkpoints are saved automatically.


## 5) Sampling / Evaluation

- Export samples on the validation/test split with a trained checkpoint:
  - `python main.py --config configs/paired_mri.yaml --sample_to_eval --gpu_ids 0 --resume_model <path-to-checkpoint.pth>`

Generated images are saved under `results/.../sample_to_eval`.


## 6) Config Overview (`configs/paired_mri.yaml`)

Top‑level sections and key fields:

- `runner`: `BBDMRunner` — diffusion runner implementation.

- `training`:
  - `n_epochs`, `n_steps`: stopping criteria (stop when either is reached).
  - `save_interval`, `sample_interval`, `validation_interval`: step intervals for checkpointing, sampling, and validation.
  - `accumulate_grad_batches`: effective batch size multiplier via grad accumulation.

- `testing`:
  - `clip_denoised`: clamp output to valid range during sampling.
  - `sample_num`: number of samples per input when using `--sample_to_eval`.

- `data`:
  - `dataset_name`: label used in result paths.
  - `dataset_type`: `mri_paired_slices` (custom dataset in this repo).
  - `dataset_config`:
    - `volume_path`: path to NIfTI (`.nii`/`.nii.gz`).
    - `image_size`: output H=W (2D slices; model is 2D).
    - `channels`: kept at `3` — slices are replicated to 3‑channel for current UNet.
    - `to_normal`: if true, tensors are scaled to `[-1, 1]`.
    - `flip`: random horizontal flip during training.
  - `train`/`val`/`test`: batch sizes and shuffling.

- `model`:
  - `model_name`: label included in result path.
  - `model_type`: `ABridge` — additive Brownian Bridge variant in pixel space.
  - `EMA`: moving‑average settings (`use_ema`, `ema_decay`, `start_ema_step`).
  - `CondStageParams`: not used directly by `ABridge` here but retained for parity.
  - `BB`:
    - `optimizer`: Adam config.
    - `lr_scheduler`: ReduceLROnPlateau config.
    - `params`:
      - `mt_type`: noise schedule type (`linear`).
      - `objective`: training objective (`noise` works well here).
      - `loss_type`: loss on the predicted objective (`l2`).
      - `skip_sample`, `sample_type`, `sample_step`: sampling schedule controls.
      - `num_timesteps`: diffusion steps (e.g., 1000).
      - `eta`, `max_var`: sampler hyperparameters.
      - `UNetParams`:
        - `image_size`: target slice size (must match `data.dataset_config.image_size`).
        - `in_channels`: `6` — concat degraded input (3ch) and condition (3ch).
        - `out_channels`: `3` — predicts objective in 3 channels.
        - `dims`: `2` — 2D UNet.
        - Other capacity/attention settings per standard UNet.


## 7) Dataset Details (`datasets/mri_paired.py`)

`mri_paired_slices` creates paired training examples on‑the‑fly from your 3T volume:
- Loads the volume once; selects non‑trivial axial slices.
- Per slice:
  1) Min‑max normalize to [0,1] with robust percentiles.
  2) Resize to `image_size` (square).
  3) Optional random horizontal flip (train only).
  4) Degrade to synthetic 1.5T via:
     - Gamma intensity shift,
     - Gaussian blur (approximate PSF),
     - Down/up‑sampling,
     - Rician noise.
  5) Replicate to 3 channels and scale to `[-1, 1]` if `to_normal` is true.
- Returns `((x_high, name), (x_low, name))` so the model learns to map `x_low → x_high`.

To customize degradation strength, edit `_degrade()` in `datasets/mri_paired.py`.


## 8) CLI Options (from `main.py`)

- `-c/--config`: path to YAML config.
- `-s/--seed`: RNG seed (default: 1234).
- `-r/--result_path`: base results dir (default: `results`).
- `-t/--train`: train mode (default True). Omit for test mode.
- `--sample_to_eval`: run sampling across the eval set.
- `--sample_at_start`: sample once right after init.
- `--save_top`: keep best checkpoints by val loss.
- `--gpu_ids`: comma‑separated GPU IDs; `-1` for CPU.
- `--port`: DDP master port.
- `--resume_model`, `--resume_optim`: resume from checkpoints.
- `--max_epoch`, `--max_steps`: override limits for quick tests.


## 9) Outputs

Under `results/<dataset_name>/<model_name>/` the runner creates:
- `image/` — periodic samples.
- `log/` — TensorBoard logs.
- `checkpoint/` — model and optimizer checkpoints.
- `samples/` — on‑demand samples (e.g., `sample_at_start`).
- `sample_to_eval/` — dataset‑wide exported samples.


## 10) Troubleshooting

- “No module named torch” → install PyTorch into the active env (see Section 1).
- “No module named nibabel” → `pip install nibabel`.
- CUDA OOM → reduce `data.train.batch_size`, set `image_size` smaller, or use `--gpu_ids -1` to verify CPU path.
- Empty dataset → verify `subject-A/data.nii.gz` path and that the volume has non‑zero slices.


## 11) Next Steps

- Tune degradation parameters to better match your real 1.5T characteristics.
- Try `objective: grad` and/or SSIM‑style loss additions for perceptual fidelity.
- If this is diffusion MRI (DWI), optionally pre‑select b0 volumes for training; the current loader takes the first vol in 4D NIfTI.
- Extend to 3D models if volumetric context is required (would need a 3D UNet and adjusted dataset).

