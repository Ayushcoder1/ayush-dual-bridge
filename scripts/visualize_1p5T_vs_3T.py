import argparse
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from datasets.mri_paired import _minmax_norm


def _load_vol(path: str) -> np.ndarray:
    nii = nib.load(path)
    data = nii.get_fdata().astype(np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Visualize synthetic 1.5T, enhanced output, "
        "and original 3T B0 for a given subject."
    )
    parser.add_argument(
        "--converted_root",
        type=str,
        required=True,
        help="Root folder with converted_1p5T (contains b0_3T.nii.gz and low_1p5T.nii.gz).",
    )
    parser.add_argument(
        "--enhanced_root",
        type=str,
        required=True,
        help="Root folder with enhanced outputs from batch_infer_synth_1p5T.py.",
    )
    parser.add_argument(
        "--subject",
        type=str,
        required=True,
        help="Subject ID (folder name, e.g., 100610).",
    )
    parser.add_argument(
        "--enhanced_name",
        type=str,
        default="enhanced_3T_from_1p5T.nii.gz",
        help="Filename of enhanced volume inside each subject folder "
             "(default: enhanced_3T_from_1p5T.nii.gz).",
    )
    parser.add_argument(
        "--slice",
        type=int,
        default=None,
        help="Axial slice index to visualize (default: middle slice of low_1p5T).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="If set, save the comparison figure next to the enhanced volume.",
    )
    args = parser.parse_args()

    conv_dir = os.path.join(args.converted_root, args.subject)
    enh_dir = os.path.join(args.enhanced_root, args.subject)

    high_path = os.path.join(conv_dir, "b0_3T.nii.gz")
    low_path = os.path.join(conv_dir, "low_1p5T.nii.gz")
    if not os.path.exists(low_path):
        alt_low = os.path.join(conv_dir, "low_1p5T_iso.nii.gz")
        if os.path.exists(alt_low):
            low_path = alt_low
    enh_path = os.path.join(enh_dir, args.enhanced_name)

    for p in (high_path, low_path, enh_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

    low = _load_vol(low_path)
    high = _load_vol(high_path)
    enh = _load_vol(enh_path)

    D = low.shape[2]
    k = args.slice if args.slice is not None else D // 2
    k = max(0, min(D - 1, k))

    # Clamp slice index for volumes that might differ slightly in depth
    k_high = max(0, min(high.shape[2] - 1, k))
    k_enh = max(0, min(enh.shape[2] - 1, k))

    sl_low = _minmax_norm(low[:, :, k])
    sl_enh = _minmax_norm(enh[:, :, k_enh])
    sl_high = _minmax_norm(high[:, :, k_high])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Synthetic 1.5T (input)", "Enhanced (model output)", "Original 3T (b0)"]
    imgs = [sl_low, sl_enh, sl_high]

    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(f"Subject {args.subject} - axial slice {k}", fontsize=14)
    plt.tight_layout()

    if args.save:
        os.makedirs(enh_dir, exist_ok=True)
        out_path = os.path.join(enh_dir, f"compare_{args.subject}_slice_{k:04d}.png")
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved comparison figure to: {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
