import argparse
import os
import csv
from PIL import Image
import torch
import numpy as np

from utils import calculate_psnr, calculate_ssim


def load_image(path, to_gray=False):
    img = Image.open(path).convert('RGB')
    if to_gray:
        img = img.convert('L').convert('RGB')
    arr = np.array(img)
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample_dir', type=str, required=True, help='Path to results/.../sample_to_eval')
    parser.add_argument('--to_gray', action='store_true', help='Convert RGB to grayscale before metrics')
    args = parser.parse_args()

    cond_dir = os.path.join(args.sample_dir, 'condition')
    gt_dir = os.path.join(args.sample_dir, 'ground_truth')
    # find the numeric step directory (e.g., 1000)
    result_dir = None
    for d in os.listdir(args.sample_dir):
        p = os.path.join(args.sample_dir, d)
        if os.path.isdir(p) and d not in ('condition', 'ground_truth'):
            result_dir = p
            break
    if result_dir is None:
        raise SystemExit('Could not find results folder in sample_to_eval (e.g., sample_to_eval/1000)')

    names = sorted([f for f in os.listdir(result_dir) if f.lower().endswith('.png')])
    matched = []
    for n in names:
        if os.path.exists(os.path.join(gt_dir, n)):
            matched.append(n)

    psnrs, ssim_list = [], []
    rows = [('name', 'psnr', 'ssim')]
    for n in matched:
        out_img = load_image(os.path.join(result_dir, n), to_gray=args.to_gray)
        gt_img = load_image(os.path.join(gt_dir, n), to_gray=args.to_gray)
        psnr = calculate_psnr(out_img, gt_img)
        ssim = calculate_ssim(out_img, gt_img)
        psnrs.append(psnr)
        ssim_list.append(ssim)
        rows.append((n, f"{psnr:.4f}", f"{ssim:.4f}"))

    avg_psnr = sum(psnrs) / max(len(psnrs), 1)
    avg_ssim = sum(ssim_list) / max(len(ssim_list), 1)
    rows.append(('AVERAGE', f"{avg_psnr:.4f}", f"{avg_ssim:.4f}"))

    out_csv = os.path.join(args.sample_dir, 'metrics.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"Evaluated {len(matched)} images")
    print(f"Average PSNR: {avg_psnr:.4f}")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print(f"Saved CSV: {out_csv}")


if __name__ == '__main__':
    main()
