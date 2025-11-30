import argparse
import os

from typing import List

import nibabel as nib
import numpy as np
import torch
import yaml

from utils import dict2namespace
from model.ResUNet3D import ResUNet3D


def normalize_volume(vol: np.ndarray):
    """
    Robust min-max normalization to [0,1] based on 1st-99th percentiles.
    Returns normalized volume and (vmin, vmax) for inverse mapping.
    """
    v = vol[np.isfinite(vol)]
    if v.size == 0:
        return vol.astype(np.float32), 0.0, 1.0
    vmin = np.percentile(v, 1.0)
    vmax = np.percentile(v, 99.0)
    if vmax <= vmin:
        vmax = vmin + 1.0
    vol_clip = np.clip(vol, vmin, vmax)
    vol_norm = (vol_clip - vmin) / (vmax - vmin)
    return vol_norm.astype(np.float32), float(vmin), float(vmax)


def enhance_volume_3d(
    model: ResUNet3D,
    device: torch.device,
    nii_path: str,
) -> tuple:
    """
    Enhance a full low_1p5T volume with ResUNet3D.
    """
    nii = nib.load(nii_path)
    data = nii.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]
    data = data.astype(np.float32)

    vol_norm, vmin, vmax = normalize_volume(data)

    # reorder to (D, H, W)
    vol_dhw = np.transpose(vol_norm, (2, 0, 1))
    vol_t = torch.from_numpy(vol_dhw[None, None, ...]).to(device)  # (1,1,D,H,W)

    with torch.no_grad():
        pred = model(vol_t)
        pred = pred.squeeze(0).squeeze(0).detach().cpu().numpy()  # (D,H,W)

    pred = np.clip(pred, 0.0, 1.0)
    vol_hw_d = np.transpose(pred, (1, 2, 0))  # back to (H,W,D)

    # inverse normalization to original intensity range
    vol_out = vol_hw_d * (vmax - vmin) + vmin
    return vol_out.astype(np.float32), nii.affine, nii.header


def main():
    parser = argparse.ArgumentParser(
        description="Enhance synthetic 1.5T volumes using a trained ResUNet3D model."
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to ResUNet3D checkpoint (resunet3d_best.pth).",
    )
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Root folder with converted_1p5T subjects "
             "(each containing low_1p5T.nii.gz or low_1p5T_iso.nii.gz).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Where to write enhanced volumes; subject subfolders will be created.",
    )
    parser.add_argument(
        "--low_name",
        type=str,
        default="low_1p5T.nii.gz",
        help="Filename of synthetic 1.5T volume inside each subject folder.",
    )
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default="-1",
        help="GPU ids (e.g., '0') or -1 for CPU.",
    )
    args = parser.parse_args()

    # Load checkpoint and config
    state = torch.load(args.ckpt, map_location="cpu")
    cfg_dict = state.get("config", None)
    if cfg_dict is None:
        raise RuntimeError("Checkpoint does not contain a saved 'config' field.")
    config = dict2namespace(cfg_dict)

    use_cpu = (args.gpu_ids == "-1" or not torch.cuda.is_available())
    device = torch.device("cpu" if use_cpu else f"cuda:{args.gpu_ids.split(',')[0]}")

    model = ResUNet3D(
        in_channels=config.model.in_channels,
        base_channels=config.model.base_channels,
        num_levels=config.model.num_levels,
    )
    model.load_state_dict(state["model"])
    model = model.to(device)
    model.eval()

    os.makedirs(args.output_root, exist_ok=True)

    subjects: List[str] = [
        d for d in sorted(os.listdir(args.input_root))
        if os.path.isdir(os.path.join(args.input_root, d))
    ]
    if not subjects:
        raise SystemExit(f"No subject folders found under {args.input_root}")

    print(f"Found {len(subjects)} subjects under {args.input_root}")

    for sid in subjects:
        in_dir = os.path.join(args.input_root, sid)
        out_dir = os.path.join(args.output_root, sid)
        os.makedirs(out_dir, exist_ok=True)

        low_path = os.path.join(in_dir, args.low_name)
        if not os.path.exists(low_path):
            alt = os.path.join(in_dir, "low_1p5T_iso.nii.gz")
            if os.path.exists(alt):
                low_path = alt
            else:
                print(f"[WARN] Skipping {sid}: could not find low volume")
                continue

        print(f"Enhancing subject {sid} from {low_path}")
        vol, affine, header = enhance_volume_3d(model, device, low_path)

        out_path = os.path.join(out_dir, "enhanced_3T_from_1p5T_resunet3d.nii.gz")
        nib.save(nib.Nifti1Image(vol, affine, header), out_path)
        print(f"  -> Saved {out_path}")

    print("Done enhancing all subjects.")


if __name__ == "__main__":
    main()

