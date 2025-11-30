import argparse
import os
from typing import Tuple

import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm

from utils import dict2namespace
from datasets.mri_paired_3d import MRIPairedVolumePatchDataset
from model.ResUNet3D import ResUNet3D, gradient_loss_3d


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_grad: float,
) -> float:
    model.train()
    total_loss = 0.0
    for low, high in tqdm(loader, desc="train", total=len(loader)):
        low = low.to(device)   # (B,1,D,H,W)
        high = high.to(device)

        pred = model(low)
        l1 = nn.functional.l1_loss(pred, high)
        loss = l1
        if lambda_grad > 0.0:
            loss = loss + lambda_grad * gradient_loss_3d(pred, high)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    lambda_grad: float,
) -> float:
    model.eval()
    total_loss = 0.0
    for low, high in tqdm(loader, desc="val", total=len(loader)):
        low = low.to(device)
        high = high.to(device)

        pred = model(low)
        l1 = nn.functional.l1_loss(pred, high)
        loss = l1
        if lambda_grad > 0.0:
            loss = loss + lambda_grad * gradient_loss_3d(pred, high)
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def main():
    parser = argparse.ArgumentParser(
        description="Train Residual 3D U-Net baseline on (low_1p5T, b0_3T) volumes."
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        required=True,
        help="YAML config for ResUNet3D (e.g., configs/resunet3d_paired_mri.yaml)",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg_dict = yaml.load(f, Loader=yaml.FullLoader)
    config = dict2namespace(cfg_dict)

    # Device
    use_cpu = (config.training.device == "cpu") or (not torch.cuda.is_available())
    device = torch.device("cpu" if use_cpu else config.training.device)

    # Datasets and loaders
    patch_size = tuple(config.data.patch_size)
    samples_per_subject = config.data.samples_per_subject

    train_dataset = MRIPairedVolumePatchDataset(
        root_dir=config.data.root_dir,
        patch_size=patch_size,
        samples_per_subject=samples_per_subject,
        stage="train",
    )
    val_dataset = MRIPairedVolumePatchDataset(
        root_dir=config.data.root_dir,
        patch_size=patch_size,
        samples_per_subject=max(1, samples_per_subject // 2),
        stage="val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )

    # Model
    model = ResUNet3D(
        in_channels=config.model.in_channels,
        base_channels=config.model.base_channels,
        num_levels=config.model.num_levels,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.lr,
        betas=(0.9, 0.999),
        weight_decay=config.training.weight_decay,
    )

    lambda_grad = config.training.lambda_grad

    # Logging setup
    os.makedirs(config.training.out_dir, exist_ok=True)
    log_dir = os.path.join(config.training.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    log_path = os.path.join(config.training.out_dir, "train_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,train_loss,val_loss\n")

    best_val = float("inf")

    for epoch in range(1, config.training.n_epochs + 1):
        print(f"Epoch {epoch}/{config.training.n_epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, device, lambda_grad)
        val_loss = validate(model, val_loader, device, lambda_grad)
        print(f"  train_loss: {train_loss:.6f}  val_loss: {val_loss:.6f}")

        # write to CSV log
        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f}\n")

        # write to TensorBoard
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.flush()

        # Save best checkpoint
        if val_loss < best_val:
            best_val = val_loss
            ckpt_path = os.path.join(config.training.out_dir, "resunet3d_best.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": cfg_dict,
                },
                ckpt_path,
            )
            print(f"  Saved best checkpoint to {ckpt_path}")

    writer.close()


if __name__ == "__main__":
    main()
