import argparse
import os
import json
import subprocess
from typing import List, Tuple

import numpy as np
import nibabel as nib


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _has_cmd(cmd: str) -> bool:
    try:
        subprocess.run([cmd, '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return True
    except Exception:
        return False


def _read_bvals(path: str) -> np.ndarray:
    with open(path, 'r') as f:
        vals = f.read().strip().split()
    return np.array([float(v) for v in vals], dtype=np.float32)


def _otsu_mask(vol: np.ndarray) -> np.ndarray:
    v = vol.astype(np.float32)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.ones_like(vol, dtype=np.uint8)
    hist, bin_edges = np.histogram(v, bins=128)
    hist = hist.astype(np.float64)
    prob = hist / (hist.sum() + 1e-8)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * (np.arange(len(hist)) + 0.5))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-8)
    k = np.argmax(sigma_b)
    thr = bin_edges[k]
    return (vol > thr).astype(np.uint8)


def _rician_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    n1 = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
    n2 = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.sqrt((img + n1) ** 2 + n2 ** 2)


def _estimate_tissue_contrast(b0: np.ndarray, brain_mask: np.ndarray) -> float:
    """
    Simple subject-level tissue contrast heuristic in [0, 1].
    Uses a robust 10th–90th percentile range within the brain.
    """
    if brain_mask is None:
        brain_mask = _otsu_mask(b0)
    brain = b0[brain_mask > 0]
    brain = brain[np.isfinite(brain)]
    if brain.size < 100:
        return 0.5
    p10, p90 = np.percentile(brain, [10.0, 90.0])
    contrast = float(max(p90 - p10, 0.0))
    # Normalize by a rough scale to clamp into [0, 1]
    norm_contrast = contrast / (p90 + 1e-8) if p90 > 0 else 0.0
    return float(np.clip(norm_contrast, 0.0, 1.0))


def _estimate_motion_level(b0: np.ndarray) -> float:
    """
    Crude motion proxy based on slice-to-slice absolute differences
    along the last axis, normalized by overall intensity.
    """
    if b0.ndim != 3 or b0.shape[2] < 2:
        return 0.0
    vol = b0.astype(np.float32)
    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)
    diff = np.abs(np.diff(vol, axis=2))
    mean_diff = float(np.mean(diff))
    mean_signal = float(np.mean(np.abs(vol))) + 1e-8
    motion = mean_diff / mean_signal
    # Clamp into [0, 1] with a soft normalization
    motion_clamped = motion / (motion + 1.0)
    return float(np.clip(motion_clamped, 0.0, 1.0))


def adaptive_degradation_params(b0: np.ndarray, brain_mask: np.ndarray = None) -> tuple:
    """
    Derive per-subject snr_scale and blur_sigma based on simple
    tissue contrast and motion heuristics.

    Returns:
        adaptive_snr_scale, adaptive_blur_sigma
    """
    tissue_contrast = _estimate_tissue_contrast(b0, brain_mask)
    motion_level = _estimate_motion_level(b0)

    # Lower tissue contrast -> more aggressive SNR reduction
    adaptive_snr_scale = 0.3 + 0.4 * (1.0 - tissue_contrast)
    # More motion -> stronger blurring
    adaptive_blur = 0.5 + 1.5 * motion_level

    return float(adaptive_snr_scale), float(adaptive_blur)


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    # very small separable Gaussian using numpy convolution
    if sigma <= 0:
        return img
    # Build 1D kernel
    radius = max(1, int(3 * sigma))
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    k /= k.sum()
    out = img.astype(np.float32)
    # Convolve along each axis
    for axis in range(3):
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode='same'), axis, out)
    return out.astype(np.float32)


def extract_b0(dwi_path: str, bvals_path: str) -> np.ndarray:
    nii = nib.load(dwi_path)
    data = nii.get_fdata().astype(np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D DWI volume, got shape {data.shape}")
    bvals = _read_bvals(bvals_path)
    if bvals.shape[0] != data.shape[3]:
        raise ValueError("bvals length does not match 4th dim of dwi")
    idx = np.where(bvals < 50)[0]
    if idx.size == 0:
        # fall back to first volume
        idx = np.array([0])
    b0 = data[..., idx].mean(axis=3)
    return b0, nii.affine, nii.header


def simulate_15t_from_3t(b0: np.ndarray, brain_mask: np.ndarray = None,
                         snr_scale: float = 0.5, blur_sigma: float = 1.0,
                         add_noise: bool = True) -> np.ndarray:
    """
    Very rough 1.5T-like simulation: lower SNR and slightly blur.
    snr_scale ~ 0.5 approximates 1.5T vs 3T SNR.

    If add_noise is False, only the blur step (and any external
    MRtrix-based resampling) is applied; no extra Rician noise is added.
    """
    x = b0.astype(np.float32)
    x = np.clip(x, 0, np.percentile(x, 99.5))
    x = x / (x.max() + 1e-8)

    sigma = None
    if add_noise:
        # Estimate sigma from background if mask provided; otherwise Otsu
        if brain_mask is None:
            brain_mask = _otsu_mask(x)
        bg = x[brain_mask == 0]
        if bg.size < 10:
            bg = x.flatten()[::64]
        sigma_bg = float(np.std(bg))
        # choose noise sigma so that SNR is reduced by snr_scale
        mean_signal = float(np.mean(x[brain_mask > 0]))
        current_snr = mean_signal / (sigma_bg + 1e-8)
        target_snr = current_snr * snr_scale
        # Rician noise sigma approximated from target snr
        sigma = max(mean_signal / (target_snr + 1e-8), 1e-3)

    y = _gaussian_blur(x, blur_sigma)
    if add_noise and sigma is not None:
        y = _rician_noise(y, sigma)
    y = np.clip(y, 0.0, 1.0)
    # scale back to original intensity range
    y = y * (b0.max() + 1e-8)
    return y.astype(np.float32)


def simulate_15t_from_3t_physics(b0: np.ndarray, brain_mask: np.ndarray = None,
                                 snr_scale: float = 0.5, add_noise: bool = True) -> np.ndarray:
    """
    Physics-inspired 1.5T-like simulation:
      - k-space low-pass filtering to mimic reduced resolution / bandwidth
      - optional Rician noise to match a target SNR scale
    """
    x = b0.astype(np.float32)
    x = np.clip(x, 0, np.percentile(x, 99.5))
    x = x / (x.max() + 1e-8)

    # k-space low-pass
    kspace = np.fft.fftn(x)
    kspace = np.fft.fftshift(kspace)
    nz, ny, nx = kspace.shape
    cz, cy, cx = nz // 2, ny // 2, nx // 2
    cutoff_frac = 0.35
    rz, ry, rx = cutoff_frac * cz, cutoff_frac * cy, cutoff_frac * cx
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    mask = (((zz - cz) / (rz + 1e-8)) ** 2 +
            ((yy - cy) / (ry + 1e-8)) ** 2 +
            ((xx - cx) / (rx + 1e-8)) ** 2) <= 1.0
    kspace_lp = kspace * mask
    y = np.fft.ifftn(np.fft.ifftshift(kspace_lp)).real.astype(np.float32)

    sigma = None
    if add_noise:
        if brain_mask is None:
            brain_mask = _otsu_mask(x)
        bg = x[brain_mask == 0]
        if bg.size < 10:
            bg = x.flatten()[::64]
        sigma_bg = float(np.std(bg))
        mean_signal = float(np.mean(x[brain_mask > 0]))
        current_snr = mean_signal / (sigma_bg + 1e-8)
        target_snr = current_snr * snr_scale
        sigma = max(mean_signal / (target_snr + 1e-8), 1e-3)

    y = np.clip(y, 0.0, 1.0)
    if add_noise and sigma is not None:
        y = _rician_noise(y, sigma)
    y = np.clip(y, 0.0, 1.0)
    y = y * (b0.max() + 1e-8)
    return y.astype(np.float32)


def try_mrtrix_resample(src_path: str, dst_path: str, voxel: float) -> bool:
    """If MRtrix is available, regrid to isotropic voxel size using mrgrid.
    Returns True on success.
    """
    if not _has_cmd('mrgrid') or not _has_cmd('mrconvert'):
        return False
    # mrgrid regrid -voxel <size>
    cmd = ['mrgrid', src_path, 'regrid', '-voxel', f'{voxel}', dst_path]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.returncode == 0 and os.path.isfile(dst_path)


def _mrtrix_preprocess_subject(sub_dir: str, out_dir: str, regrid_size: str = None) -> Tuple[str, str, str]:
    """
    Run an MRtrix3-based DWI preprocessing pipeline in out_dir and return:
      dwi_path (NIfTI), bvals_path, mask_path

    The pipeline mirrors the sequence suggested by your supervisor:
      1) mrconvert dwi.nii.gz dwi.mif -fslgrad dwi.bvec dwi.bval
      2) mrgrid <preprocessed>.mif regrid -size <regrid_size> out.mif
         3) dwi2mask out.mif out_mask.nii.gz
         4) mrconvert out.mif out.nii.gz -export_grad_fsl bvecs bvals

    Assumes MRtrix3 is installed and available on PATH.
    """
    # Use absolute paths for all inputs/outputs since we set cwd=out_dir
    sub_dir_abs = os.path.abspath(sub_dir)
    out_dir_abs = os.path.abspath(out_dir)

    dwi_nii = os.path.join(sub_dir_abs, 'dwi.nii.gz')
    # Try common FSL gradient filenames
    bvec_candidates = ['dwi.bvec', 'bvecs']
    bval_candidates = ['dwi.bval', 'bvals']
    bvec_path = None
    bval_path = None
    for name in bvec_candidates:
        p = os.path.join(sub_dir_abs, name)
        if os.path.exists(p):
            bvec_path = p
            break
    for name in bval_candidates:
        p = os.path.join(sub_dir_abs, name)
        if os.path.exists(p):
            bval_path = p
            break

    if not os.path.exists(dwi_nii) or bvec_path is None or bval_path is None:
        raise FileNotFoundError(f"Missing dwi.nii.gz or gradient files in {sub_dir}")

    if not _has_cmd('mrconvert') or not _has_cmd('mrgrid') or not _has_cmd('dwi2mask'):
        raise RuntimeError("MRtrix3 commands (mrconvert, mrgrid, dwi2mask) are required but not found on PATH.")

    _ensure_dir(out_dir_abs)

    dwi_mif = os.path.join(out_dir_abs, 'dwi.mif')
    out_mif = os.path.join(out_dir_abs, 'out.mif')
    mask_path = os.path.join(out_dir_abs, 'out_mask.nii.gz')
    out_nii = os.path.join(out_dir_abs, 'out.nii.gz')
    out_bvals = os.path.join(out_dir_abs, 'bvals')

    # 1) Convert NIfTI + FSL grads to .mif (baseline DWI)
    # This also ensures gradient information is attached to a MIF, in case a
    # later preprocessed MIF is not available.
    cmd1 = ['mrconvert', dwi_nii, dwi_mif, '-fslgrad', bvec_path, bval_path]
    r1 = subprocess.run(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=out_dir_abs)
    if r1.returncode != 0 or not os.path.exists(dwi_mif):
        raise RuntimeError(f"mrconvert failed for {sub_dir}:\n{r1.stderr.decode('utf-8', errors='ignore')}")

    # Prefer a preprocessed DWI if available (e.g., DWI_denoised_unringed_preproc_unbiased.mif),
    # otherwise fall back to the freshly-created dwi.mif.
    preproc_mif = os.path.join(sub_dir_abs, 'DWI_denoised_unringed_preproc_unbiased.mif')
    grid_input = preproc_mif if os.path.exists(preproc_mif) else dwi_mif

    # 2) Regrid to desired size (if provided), otherwise just copy grid
    cmd2 = ['mrgrid', grid_input, 'regrid']
    if regrid_size is not None:
        cmd2 += ['-size', regrid_size]
    cmd2.append(out_mif)
    r2 = subprocess.run(cmd2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=out_dir_abs)
    if r2.returncode != 0 or not os.path.exists(out_mif):
        raise RuntimeError(f"mrgrid regrid failed for {sub_dir}:\n{r2.stderr.decode('utf-8', errors='ignore')}")

    # 3) Brain mask
    cmd3 = ['dwi2mask', out_mif, mask_path]
    r3 = subprocess.run(cmd3, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=out_dir_abs)
    if r3.returncode != 0 or not os.path.exists(mask_path):
        raise RuntimeError(f"dwi2mask failed for {sub_dir}:\n{r3.stderr.decode('utf-8', errors='ignore')}")

    # 4) Convert back to NIfTI and export FSL grads
    cmd4 = ['mrconvert', out_mif, out_nii, '-export_grad_fsl', 'bvecs', 'bvals']
    r4 = subprocess.run(cmd4, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=out_dir_abs)
    bvals_exists = os.path.exists(out_bvals)
    if r4.returncode != 0 or not os.path.exists(out_nii) or not bvals_exists:
        raise RuntimeError(f"mrconvert (export_grad_fsl) failed for {sub_dir}:\n{r4.stderr.decode('utf-8', errors='ignore')}")

    return out_nii, out_bvals, mask_path


def convert_subject(sub_dir: str, out_dir: str, args) -> Tuple[str, str]:
    # Option 1: use MRtrix3 preprocessing to create a clean / regridded DWI + mask
    if args.use_mrtrix:
        dwi_mrtrix, bvals_mrtrix, mask_path = _mrtrix_preprocess_subject(
            sub_dir, out_dir, regrid_size=args.mrtrix_regrid_size
        )

        # If the user requested no additional noise, interpret this as:
        # "only use MRtrix commands to derive synthetic 1.5T", i.e.:
        #   - high-quality target: B0 from original DWI
        #   - low-quality input:  B0 from MRtrix-regridded DWI
        if args.no_noise:
            _ensure_dir(out_dir)

            # Original 3T DWI + bvals
            dwi_orig = os.path.join(sub_dir, 'dwi.nii.gz')
            bval_candidates = ['dwi.bval', 'bvals']
            bvals_orig = None
            for name in bval_candidates:
                p = os.path.join(sub_dir, name)
                if os.path.exists(p):
                    bvals_orig = p
                    break
            if not os.path.exists(dwi_orig) or bvals_orig is None:
                raise FileNotFoundError(f"Missing original dwi.nii.gz or bvals in {sub_dir}")

            # B0 from original 3T DWI (target)
            b0_high, affine_high, header_high = extract_b0(dwi_orig, bvals_orig)
            b0_path = os.path.join(out_dir, 'b0_3T.nii.gz')
            nib.save(nib.Nifti1Image(b0_high, affine_high, header_high), b0_path)

            # B0 from MRtrix-regridded DWI (synthetic 1.5T-like input; MRtrix-only degradation)
            b0_low, affine_low, header_low = extract_b0(dwi_mrtrix, bvals_mrtrix)
            low_path = os.path.join(out_dir, 'low_1p5T.nii.gz')
            nib.save(nib.Nifti1Image(b0_low, affine_low, header_low), low_path)

            # Optional isotropic resample via MRtrix to --vox_mm
            if args.vox_mm is not None:
                b0_iso = os.path.join(out_dir, 'b0_3T_iso.nii.gz')
                low_iso = os.path.join(out_dir, 'low_1p5T_iso.nii.gz')
                ok1 = try_mrtrix_resample(b0_path, b0_iso, args.vox_mm)
                ok2 = try_mrtrix_resample(low_path, low_iso, args.vox_mm)
                if ok1 and ok2:
                    b0_path, low_path = b0_iso, low_iso

            return b0_path, low_path

        # Otherwise, fall through and use the Python degradation model on B0
        dwi = dwi_mrtrix
        bvals = bvals_mrtrix
    else:
        dwi = os.path.join(sub_dir, 'dwi.nii.gz')
        bvals = os.path.join(sub_dir, 'bvals')
        mask_path = os.path.join(sub_dir, 'nodif_brain_mask.nii.gz')
        if not os.path.exists(dwi) or not os.path.exists(bvals):
            raise FileNotFoundError(f"Missing DWI or bvals in {sub_dir}")

    _ensure_dir(out_dir)
    # 1) extract mean b0 (3T proxy)
    b0, affine, header = extract_b0(dwi, bvals)
    b0_path = os.path.join(out_dir, 'b0_3T.nii.gz')
    nib.save(nib.Nifti1Image(b0, affine, header), b0_path)

    # brain mask if available
    brain_mask = None
    if os.path.exists(mask_path):
        brain_mask = nib.load(mask_path).get_fdata().astype(np.float32) > 0.5

    # 2) simulate 1.5T (Python-based degradation)
    if getattr(args, "adaptive_degradation", False):
        snr_scale_subj, blur_sigma_subj = adaptive_degradation_params(b0, brain_mask)
    else:
        snr_scale_subj, blur_sigma_subj = args.snr_scale, args.blur_sigma

    if getattr(args, "physics_degradation", False):
        low = simulate_15t_from_3t_physics(
            b0,
            brain_mask,
            snr_scale=snr_scale_subj,
            add_noise=not args.no_noise,
        )
    else:
        low = simulate_15t_from_3t(
            b0,
            brain_mask,
            snr_scale=snr_scale_subj,
            blur_sigma=blur_sigma_subj,
            add_noise=not args.no_noise,
        )
    low_path = os.path.join(out_dir, 'low_1p5T.nii.gz')
    nib.save(nib.Nifti1Image(low, affine, header), low_path)

    # 3) optional isotropic resample via MRtrix to --vox_mm
    if args.vox_mm is not None:
        # Resample both volumes to keep them aligned
        b0_iso = os.path.join(out_dir, 'b0_3T_iso.nii.gz')
        low_iso = os.path.join(out_dir, 'low_1p5T_iso.nii.gz')
        ok1 = try_mrtrix_resample(b0_path, b0_iso, args.vox_mm)
        ok2 = try_mrtrix_resample(low_path, low_iso, args.vox_mm)
        if ok1 and ok2:
            b0_path, low_path = b0_iso, low_iso

    return b0_path, low_path


def discover_subjects(src_root: str) -> List[str]:
    subs = []
    for name in sorted(os.listdir(src_root)):
        p = os.path.join(src_root, name)
        if os.path.isdir(p):
            # require at least a DWI NIfTI and some form of bvals file
            dwi_path = os.path.join(p, 'dwi.nii.gz')
            bvals_candidates = ['bvals', 'dwi.bval']
            has_bvals = any(os.path.exists(os.path.join(p, fname)) for fname in bvals_candidates)
            if os.path.exists(dwi_path) and has_bvals:
                subs.append(p)
    return subs


def main():
    ap = argparse.ArgumentParser(description='Create and save 1.5T-like datasets from DWI folders')
    ap.add_argument('--src_root', required=True, help='Root with subject folders (each containing dwi.nii.gz, bvals)')
    ap.add_argument('--out_root', required=True, help='Where to write converted pairs')
    ap.add_argument('--vox_mm', type=float, default=None, help='Optional isotropic voxel size (e.g., 1.5) via MRtrix mrgrid')
    ap.add_argument('--snr_scale', type=float, default=0.5, help='Target SNR scale vs 3T (~0.5 approximates 1.5T)')
    ap.add_argument('--blur_sigma', type=float, default=1.0, help='Gaussian blur sigma (voxels) before noise')
    ap.add_argument('--adaptive_degradation', action='store_true',
                    help='Use per-subject adaptive snr_scale and blur_sigma based on B0 contrast and motion.')
    ap.add_argument('--no_noise', action='store_true',
                    help='If set, do not add simulated Rician noise; rely only on blur/MRtrix resampling.')
    ap.add_argument('--use_mrtrix', action='store_true',
                    help='If set, run MRtrix3 preprocessing (mrconvert/mrgrid/dwi2mask) to create a clean DWI '
                         'and mask before extracting B0 and simulating 1.5T. Requires mrconvert, mrgrid, dwi2mask.')
    ap.add_argument('--physics_degradation', action='store_true',
                    help='Use a k-space low-pass + Rician noise degradation model instead of Gaussian blur.')
    ap.add_argument('--mrtrix_regrid_size', type=str, default=None,
                    help='Optional argument to pass to "mrgrid ... regrid -size <SIZE>". '
                         'Example: "145,174,145". If omitted, mrgrid regrid is run without -size.')
    args = ap.parse_args()

    _ensure_dir(args.out_root)

    subj_dirs = discover_subjects(args.src_root)
    if len(subj_dirs) == 0:
        raise RuntimeError(f"No subjects found under {args.src_root}")

    index = []
    for sdir in subj_dirs:
        sid = os.path.basename(sdir.rstrip('/\\'))
        odir = os.path.join(args.out_root, sid)
        _ensure_dir(odir)
        print(f"Converting {sid} ...")
        b0_path, low_path = convert_subject(sdir, odir, args)
        index.append({'subject': sid, 'high': b0_path, 'low': low_path})

    with open(os.path.join(args.out_root, 'pairs.json'), 'w') as f:
        json.dump(index, f, indent=2)
    print(f"Wrote pairs index: {os.path.join(args.out_root, 'pairs.json')}")
    print("Done.")


if __name__ == '__main__':
    main()
