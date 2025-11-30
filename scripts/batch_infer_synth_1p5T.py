import argparse
import os
from typing import Tuple, List

import numpy as np
import nibabel as nib
import torch
import yaml

from utils import dict2namespace
from model.BrownianBridge.ABridge import ABridgeModel
try:
    from model.BrownianBridge.ABridge import ABridgeHybridModel
except Exception:
    ABridgeHybridModel = None
from datasets.mri_paired import _minmax_norm, _resize


def to_3ch(x01: np.ndarray) -> np.ndarray:
    return np.stack([x01, x01, x01], axis=0).astype(np.float32)


def enhance_volume(
    net: ABridgeModel,
    config,
    device: torch.device,
    nii_path: str,
) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Header]:
    nii = nib.load(nii_path)
    data = nii.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]

    data = data.astype(np.float32)
    H, W, D = data.shape

    image_size = config.data.dataset_config.image_size
    to_normal = config.data.dataset_config.to_normal

    slices: List[np.ndarray] = []
    with torch.no_grad():
        for k in range(D):
            sl = data[:, :, k]
            if np.nanstd(sl) < 1e-6:
                slices.append(np.zeros((H, W), dtype=np.float32))
                continue

            sl01 = _minmax_norm(sl)
            sl01_res = _resize(sl01, (image_size, image_size))
            y = to_3ch(sl01_res)
            if to_normal:
                y = (y - 0.5) * 2.0
            y_t = torch.from_numpy(y).unsqueeze(0).to(device)

            out = net.sample(y_t, clip_denoised=True)
            out = out.squeeze(0).detach().cpu().numpy()

            if to_normal:
                out = out / 2.0 + 0.5
            out = np.clip(out, 0.0, 1.0)

            gray = out.mean(axis=0)
            gray_hw = _resize(gray, (H, W))
            slices.append(gray_hw.astype(np.float32))

    vol = np.stack(slices, axis=-1)  # (H, W, D)
    return vol, nii.affine, nii.header


def main():
    parser = argparse.ArgumentParser(
        description="Enhance synthetic 1.5T NIfTI volumes (low_1p5T) "
        "to 3T-like outputs using a trained ABridge model."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML config used for training "
             "(e.g., results/.../checkpoint/config.yaml)",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to model checkpoint (e.g., latest_model_50.pth).",
    )
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Root folder with converted_1p5T subjects "
             "(each containing low_1p5T.nii.gz and b0_3T.nii.gz).",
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

    with open(args.config, "r") as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    config = dict2namespace(dict_config)

    use_cpu = (args.gpu_ids == "-1" or not torch.cuda.is_available())
    device = torch.device("cpu" if use_cpu else f"cuda:{args.gpu_ids.split(',')[0]}")

    model_type = getattr(config.model, "model_type", "ABridge")
    if model_type == "ABridgeHybrid" and ABridgeHybridModel is not None:
        net = ABridgeHybridModel(config.model)
    else:
        net = ABridgeModel(config.model)

    state = torch.load(args.ckpt, map_location="cpu")
    net.load_state_dict(state["model"])
    net = net.to(device)
    net.eval()

    os.makedirs(args.output_root, exist_ok=True)

    subjects = [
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
        vol, affine, header = enhance_volume(net, config, device, low_path)

        out_path = os.path.join(out_dir, "enhanced_3T_from_1p5T.nii.gz")
        nib.save(nib.Nifti1Image(vol, affine, header), out_path)
        print(f"  -> Saved {out_path}")

    print("Done enhancing all subjects.")


if __name__ == "__main__":
    main()
