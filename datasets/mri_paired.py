import os
from typing import Tuple, List, Dict

import numpy as np
import nibabel as nib

import torch
from torch.utils.data import Dataset

from Register import Registers


def _minmax_norm(slice2d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    vmin = np.percentile(slice2d, 1.0)
    vmax = np.percentile(slice2d, 99.0)
    slice2d = np.clip(slice2d, vmin, vmax)
    rng = max(vmax - vmin, eps)
    return (slice2d - vmin) / rng


def _gamma(img: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    return np.power(img, gamma)


def _gaussian_kernel(ks: int, sigma: float) -> np.ndarray:
    ax = np.arange(-ks // 2 + 1., ks // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    kernel = kernel / (np.sum(kernel) + 1e-8)
    return kernel.astype(np.float32)


def _conv2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # simple valid padding convolution then pad back to original size
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    img_pad = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            region = img_pad[i:i+kh, j:j+kw]
            out[i, j] = np.sum(region * kernel)
    return out


def _rician_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    n1 = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
    n2 = np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.sqrt((img + n1) ** 2 + n2 ** 2)


def _resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    # nearest-neighbor resize to avoid external deps
    h, w = img.shape
    new_h, new_w = size
    y_idx = (np.linspace(0, h - 1, new_h)).astype(np.float32)
    x_idx = (np.linspace(0, w - 1, new_w)).astype(np.float32)
    y0 = np.floor(y_idx).astype(int)
    x0 = np.floor(x_idx).astype(int)
    y0 = np.clip(y0, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    out = img[y0][:, x0]
    return out


@Registers.datasets.register_with_name('mri_paired_slices')
class MRIPairedSlicesDataset(Dataset):
    """
    Paired MRI dataset that creates synthetic 1.5T-like slices on-the-fly from a 3T volume.

    Returns: ((x_high, name), (x_low, name)) where x_low is degraded from x_high.
    """

    def __init__(self, dataset_config, stage: str = 'train'):
        super().__init__()
        self.volume_path = getattr(dataset_config, 'volume_path', None)
        if self.volume_path is None or not os.path.exists(self.volume_path):
            raise FileNotFoundError(f"volume_path not found: {self.volume_path}")

        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.flip = dataset_config.flip if stage == 'train' else False
        self.to_normal = dataset_config.to_normal

        # load the volume once
        nii = nib.load(self.volume_path)
        data = nii.get_fdata()
        # handle 4D by taking the first volume
        if data.ndim == 4:
            data = data[..., 0]

        # collect axial slices with non-zero content
        self.slices = []
        for k in range(data.shape[2]):
            sl = data[:, :, k].astype(np.float32)
            if np.nanstd(sl) < 1e-6:
                continue
            self.slices.append(sl)

        # split indices per stage
        n = len(self.slices)
        idx_train = int(0.8 * n)
        idx_val = int(0.9 * n)
        if stage == 'train':
            self.slice_indices = list(range(0, idx_train))
        elif stage == 'val':
            self.slice_indices = list(range(idx_train, idx_val))
        else:
            self.slice_indices = list(range(idx_val, n))

    def __len__(self):
        return len(self.slice_indices)

    def _degrade(self, img01: np.ndarray) -> np.ndarray:
        # Intensity down-scaling (gamma > 1)
        gamma = np.random.uniform(1.1, 1.6)
        out = _gamma(img01, gamma)

        # Spatial blurring
        sigma = np.random.uniform(0.6, 1.6)
        ks = int(max(3, 2 * int(3 * sigma) + 1))  # odd kernel size ~ 3*sigma
        kernel = _gaussian_kernel(ks, sigma)
        out = _conv2d(out, kernel)

        # Down/Up sampling
        scale = np.random.uniform(0.5, 0.9)
        small_h = max(8, int(self.image_size[0] * scale))
        small_w = max(8, int(self.image_size[1] * scale))
        out_small = _resize(out, (small_h, small_w))
        out = _resize(out_small, self.image_size)

        # Rician noise
        sigma_n = np.random.uniform(0.02, 0.08)
        out = _rician_noise(out, sigma=sigma_n)

        # Clip
        out = np.clip(out, 0.0, 1.0)
        return out

    def __getitem__(self, i):
        idx = self.slice_indices[i]
        sl = self.slices[idx]

        # normalize to [0,1]
        sl01 = _minmax_norm(sl)

        # resize/crop to square image_size
        h, w = sl01.shape
        target_h, target_w = self.image_size
        # simple resize to target
        sl01 = _resize(sl01, (target_h, target_w))

        # optional flip
        if self.flip and (np.random.rand() > 0.5):
            sl01 = np.fliplr(sl01).copy()

        # create degraded pair
        low01 = self._degrade(sl01)

        # to 3-channel by replication
        high = np.stack([sl01, sl01, sl01], axis=0).astype(np.float32)
        low = np.stack([low01, low01, low01], axis=0).astype(np.float32)

        # to [-1,1] if requested
        if self.to_normal:
            high = (high - 0.5) * 2.0
            low = (low - 0.5) * 2.0
            high = np.clip(high, -1.0, 1.0)
            low = np.clip(low, -1.0, 1.0)

        # to torch tensors
        high_t = torch.from_numpy(high)
        low_t = torch.from_numpy(low)

        name = f"slice_{idx:04d}"
        return (high_t, name), (low_t, name)


@Registers.datasets.register_with_name('mri_paired_slices_disk')
class MRIPairedSlicesDiskDataset(Dataset):
    """
    Paired MRI dataset that reads precomputed high/low NIfTI volumes from disk
    and yields aligned axial slices.

    Directory layout expected (one subfolder per subject):
        root_dir/<subject>/b0_3T.nii.gz        (target/high)
        root_dir/<subject>/low_1p5T.nii.gz     (input/low)

    Config fields (dataset_config):
      - root_dir: str
      - high_name: str = 'b0_3T.nii.gz'
      - low_name:  str = 'low_1p5T.nii.gz'
      - image_size: int
      - to_normal: bool
      - flip: bool (train only)
    """

    def __init__(self, dataset_config, stage: str = 'train'):
        super().__init__()
        self.root_dir: str = getattr(dataset_config, 'root_dir', None)
        if self.root_dir is None or not os.path.isdir(self.root_dir):
            raise FileNotFoundError(f"root_dir not found: {self.root_dir}")

        self.high_name: str = getattr(dataset_config, 'high_name', 'b0_3T.nii.gz')
        self.low_name: str = getattr(dataset_config, 'low_name', 'low_1p5T.nii.gz')
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.flip = dataset_config.flip if stage == 'train' else False
        self.to_normal = dataset_config.to_normal
        # If True, preload all volumes into memory once at initialization.
        # This avoids repeated nibabel I/O in __getitem__ and greatly speeds up training,
        # at the cost of higher RAM usage.
        self.in_memory: bool = getattr(dataset_config, 'in_memory', True)

        # Discover subject pairs
        subjects = [d for d in sorted(os.listdir(self.root_dir))
                    if os.path.isdir(os.path.join(self.root_dir, d))]

        pairs: List[Dict] = []
        for sid in subjects:
            d = os.path.join(self.root_dir, sid)
            hp = os.path.join(d, self.high_name)
            lp = os.path.join(d, self.low_name)
            if os.path.exists(hp) and os.path.exists(lp):
                pairs.append({'sid': sid, 'high': hp, 'low': lp})

        if len(pairs) == 0:
            raise RuntimeError(f"No subject pairs found under {self.root_dir}")

        # Split by subjects (80/10/10)
        n = len(pairs)
        idx_train = int(0.8 * n)
        idx_val = int(0.9 * n)
        if stage == 'train':
            pairs = pairs[:idx_train]
        elif stage == 'val':
            pairs = pairs[idx_train:idx_val]
        else:
            pairs = pairs[idx_val:]

        # Build index mapping from global slice -> (pair_idx, slice_idx)
        self.pairs = pairs
        self.offsets: List[int] = []
        self.depths: List[int] = []
        self._length: int = 0

        # Optionally preload volumes into memory
        self._high_vols: List[np.ndarray] = []
        self._low_vols: List[np.ndarray] = []

        total = 0
        for p in self.pairs:
            if self.in_memory:
                h = nib.load(p['high']).get_fdata().astype(np.float32)
                l = nib.load(p['low']).get_fdata().astype(np.float32)
                if h.ndim == 4:
                    h = h[..., 0]
                if l.ndim == 4:
                    l = l[..., 0]
                if h.shape != l.shape:
                    raise ValueError(f"Shape mismatch for pair {p['sid']}: high {h.shape}, low {l.shape}")
                d = h.shape[2]
                self._high_vols.append(h)
                self._low_vols.append(l)
            else:
                # Load header to get depth; avoid reading full data
                hdr = nib.load(p['high'])
                shape = hdr.shape
                if len(shape) == 4:
                    shape = shape[:3]
                d = shape[2]
            self.depths.append(d)
            self.offsets.append(total)
            total += d
        self._length = total

    def __len__(self):
        return self._length

    def _fetch(self, pair_idx: int):
        if self.in_memory:
            h = self._high_vols[pair_idx]
            l = self._low_vols[pair_idx]
            return h, l
        else:
            p = self.pairs[pair_idx]
            h = nib.load(p['high']).get_fdata().astype(np.float32)
            l = nib.load(p['low']).get_fdata().astype(np.float32)
            # Handle 4D by taking first vol if needed
            if h.ndim == 4:
                h = h[..., 0]
            if l.ndim == 4:
                l = l[..., 0]
            return h, l

    def __getitem__(self, i):
        # locate pair and slice index
        # binary search over offsets could be used; linear scan suffices for small N
        pair_idx = 0
        while pair_idx + 1 < len(self.offsets) and i >= self.offsets[pair_idx + 1]:
            pair_idx += 1
        k = i - self.offsets[pair_idx]

        hvol, lvol = self._fetch(pair_idx)
        if k >= hvol.shape[2]:
            k = hvol.shape[2] - 1

        hs = hvol[:, :, k]
        ls = lvol[:, :, k]

        # Normalize and resize
        hs01 = _minmax_norm(hs)
        ls01 = _minmax_norm(ls)
        hs01 = _resize(hs01, self.image_size)
        ls01 = _resize(ls01, self.image_size)

        if self.flip and (np.random.rand() > 0.5):
            hs01 = np.fliplr(hs01).copy()
            ls01 = np.fliplr(ls01).copy()

        high = np.stack([hs01, hs01, hs01], axis=0).astype(np.float32)
        low = np.stack([ls01, ls01, ls01], axis=0).astype(np.float32)

        if self.to_normal:
            high = (high - 0.5) * 2.0
            low = (low - 0.5) * 2.0
            high = np.clip(high, -1.0, 1.0)
            low = np.clip(low, -1.0, 1.0)

        sid = self.pairs[pair_idx]['sid']
        name = f"{sid}_slice_{k:04d}"
        return (torch.from_numpy(high), name), (torch.from_numpy(low), name)
