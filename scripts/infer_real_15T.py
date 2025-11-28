import argparse
import os
import numpy as np
import nibabel as nib
from PIL import Image

import torch
import yaml

from utils import dict2namespace
from model.BrownianBridge.ABridge import ABridgeModel
from datasets.mri_paired import _minmax_norm, _resize


def to_3ch(x01):
    return np.stack([x01, x01, x01], axis=0).astype(np.float32)


def save_png_grid(slices, out_dir, prefix='out'):
    os.makedirs(out_dir, exist_ok=True)
    for i, x in enumerate(slices):
        # x: (C,H,W) in [0,1]
        x = np.clip(x, 0.0, 1.0)
        x8 = (x * 255.0 + 0.5).astype(np.uint8)
        img = Image.fromarray(x8.transpose(1, 2, 0))
        img.save(os.path.join(out_dir, f"{prefix}_{i:04d}.png"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--input', type=str, required=True, help='Path to real 1.5T NIfTI file')
    p.add_argument('--output_dir', type=str, default='outputs/real15T_infer')
    p.add_argument('--gpu_ids', type=str, default='-1')
    args = p.parse_args()

    with open(args.config, 'r') as f:
        dict_config = yaml.load(f, Loader=yaml.FullLoader)
    config = dict2namespace(dict_config)

    use_cpu = (args.gpu_ids == '-1' or not torch.cuda.is_available())
    device = torch.device('cpu' if use_cpu else f'cuda:{args.gpu_ids.split(",")[0]}')

    # build model
    net = ABridgeModel(config.model)
    state = torch.load(args.ckpt, map_location='cpu')
    net.load_state_dict(state['model'])
    net = net.to(device)
    net.eval()

    # data
    nii = nib.load(args.input)
    data = nii.get_fdata()
    if data.ndim == 4:
        data = data[..., 0]

    H, W, D = data.shape
    image_size = config.data.dataset_config.image_size
    to_normal = config.data.dataset_config.to_normal

    outs = []
    with torch.no_grad():
        for k in range(D):
            sl = data[:, :, k].astype(np.float32)
            if np.nanstd(sl) < 1e-6:
                outs.append(np.zeros((3, H, W), dtype=np.float32))
                continue
            sl01 = _minmax_norm(sl)
            # resize to model size
            sl01_res = _resize(sl01, (image_size, image_size))
            y = to_3ch(sl01_res)
            if to_normal:
                y = (y - 0.5) * 2.0
            y_t = torch.from_numpy(y).unsqueeze(0).to(device)

            out = net.sample(y_t, clip_denoised=True)
            out = out.squeeze(0).detach().cpu().numpy()
            # back to [0,1]
            if to_normal:
                out = out / 2.0 + 0.5
            out = np.clip(out, 0.0, 1.0)

            # resize back to original slice size
            chs = []
            for c in range(out.shape[0]):
                chs.append(_resize(out[c], (H, W)))
            out_hw = np.stack(chs, axis=0)
            outs.append(out_hw.astype(np.float32))

    outs = np.stack(outs, axis=-1)  # (C,H,W,D)
    # convert to grayscale by averaging channels
    outs_gray = outs.mean(axis=0)  # (H,W,D)

    os.makedirs(args.output_dir, exist_ok=True)
    # save nifti
    nii_out = nib.Nifti1Image(outs_gray, affine=nii.affine, header=nii.header)
    nib.save(nii_out, os.path.join(args.output_dir, 'enhanced.nii.gz'))
    # save pngs
    save_png_grid([outs[:, :, :, i] for i in range(outs.shape[-1])], os.path.join(args.output_dir, 'png'), prefix='slice')

    print(f"Saved NIfTI: {os.path.join(args.output_dir, 'enhanced.nii.gz')}")
    print(f"Saved PNGs under: {os.path.join(args.output_dir, 'png')}")


if __name__ == '__main__':
    main()

