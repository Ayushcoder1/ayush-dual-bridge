import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.down(x)


class Up3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x):
        return self.up(x)


class ResUNet3D(nn.Module):
    """
    Residual 3D U-Net for low_1p5T -> b0_3T.
    Predicts a residual r; final output is x_low + r.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        num_levels: int = 4,
    ):
        super().__init__()
        chs = [base_channels * (2 ** i) for i in range(num_levels)]

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()

        self.enc_blocks.append(ConvBlock3D(in_channels, chs[0]))
        for i in range(1, num_levels):
            self.downs.append(Down3D(chs[i - 1], chs[i]))
            self.enc_blocks.append(ConvBlock3D(chs[i], chs[i]))

        # Bottleneck
        self.bottleneck = ConvBlock3D(chs[-1], chs[-1])

        # Decoder
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        for i in range(num_levels - 1, 0, -1):
            self.ups.append(Up3D(chs[i], chs[i - 1]))
            self.dec_blocks.append(ConvBlock3D(chs[i], chs[i - 1]))

        # Output conv (residual)
        self.out_conv = nn.Conv3d(chs[0], in_channels, kernel_size=1)

    def forward(self, x):
        # x: (B, C=1, D, H, W)
        skips = []
        h = x
        # encoder
        for i, enc in enumerate(self.enc_blocks):
            h = enc(h)
            skips.append(h)
            if i < len(self.downs):
                h = self.downs[i](h)

        # bottleneck
        h = self.bottleneck(h)

        # decoder
        for i, up in enumerate(self.ups):
            h = up(h)
            skip = skips[-(i + 2)]  # skip from corresponding encoder level
            # adjust spatial size in case of rounding
            if h.shape[-3:] != skip.shape[-3:]:
                dh = min(h.shape[-3], skip.shape[-3])
                hh = min(h.shape[-2], skip.shape[-2])
                wh = min(h.shape[-1], skip.shape[-1])
                h = h[..., :dh, :hh, :wh]
                skip = skip[..., :dh, :hh, :wh]
            h = torch.cat([h, skip], dim=1)
            h = self.dec_blocks[i](h)

        residual = self.out_conv(h)
        return x + residual


def gradient_loss_3d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Simple 3D gradient loss: L1 on finite differences along D, H, W.
    pred, target: (B, C, D, H, W)
    """
    dz_pred = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
    dz_tgt = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
    dy_pred = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    dy_tgt = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    dx_pred = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    dx_tgt = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    loss = (
        F.l1_loss(dz_pred, dz_tgt) +
        F.l1_loss(dy_pred, dy_tgt) +
        F.l1_loss(dx_pred, dx_tgt)
    ) / 3.0
    return loss

