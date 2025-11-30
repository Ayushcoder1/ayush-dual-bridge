import os
from typing import List, Dict, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


class MRIPairedVolumePatchDataset(Dataset):
    """
    3D paired MRI dataset for residual U-Net training.

    Expects a directory layout identical to the 2D disk dataset:
        root_dir/<subject>/b0_3T.nii.gz        (target/high)
        root_dir/<subject>/low_1p5T.nii.gz     (input/low)

    For each subject, we load the volumes into memory once, normalize both
    using a robust range estimated from the high-volume, and then sample
    random 3D patches on-the-fly.

    Returns per sample:
        low_patch:  torch.FloatTensor, shape (1, D, H, W), in [0, 1]
        high_patch: torch.FloatTensor, shape (1, D, H, W), in [0, 1]
    """

    def __init__(
        self,
        root_dir: str,
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        samples_per_subject: int = 128,
        stage: str = "train",
    ):
        super().__init__()
        self.root_dir = root_dir
        self.patch_size = tuple(int(x) for x in patch_size)
        self.samples_per_subject = int(samples_per_subject)

        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError(f"root_dir not found: {self.root_dir}")

        subjects = [
            d for d in sorted(os.listdir(self.root_dir))
            if os.path.isdir(os.path.join(self.root_dir, d))
        ]

        pairs: List[Dict] = []
        for sid in subjects:
            d = os.path.join(self.root_dir, sid)
            hp = os.path.join(d, "b0_3T.nii.gz")
            lp = os.path.join(d, "low_1p5T.nii.gz")
            if os.path.exists(hp) and os.path.exists(lp):
                pairs.append({"sid": sid, "high": hp, "low": lp})

        if len(pairs) == 0:
            raise RuntimeError(f"No subject pairs found under {self.root_dir}")

        # simple subject-level split 80/10/10
        n = len(pairs)
        idx_train = int(0.8 * n)
        idx_val = int(0.9 * n)
        if stage == "train":
            pairs = pairs[:idx_train]
        elif stage == "val":
            pairs = pairs[idx_train:idx_val]
        else:
            pairs = pairs[idx_val:]

        self.pairs = pairs

        # preload volumes into memory
        self._high_vols: List[np.ndarray] = []
        self._low_vols: List[np.ndarray] = []
        for p in self.pairs:
            h = nib.load(p["high"]).get_fdata().astype(np.float32)
            l = nib.load(p["low"]).get_fdata().astype(np.float32)
            if h.ndim == 4:
                h = h[..., 0]
            if l.ndim == 4:
                l = l[..., 0]
            if h.shape != l.shape:
                raise ValueError(f"Shape mismatch for pair {p['sid']}: high {h.shape}, low {l.shape}")

            # robust normalization based on high-volume
            v = h[np.isfinite(h)]
            if v.size == 0:
                vmin, vmax = 0.0, 1.0
            else:
                vmin = np.percentile(v, 1.0)
                vmax = np.percentile(v, 99.0)
                if vmax <= vmin:
                    vmax = vmin + 1.0

            def _norm(vol: np.ndarray) -> np.ndarray:
                vol = np.clip(vol, vmin, vmax)
                vol = (vol - vmin) / (vmax - vmin)
                return vol.astype(np.float32)

            self._high_vols.append(_norm(h))
            self._low_vols.append(_norm(l))

        # dataset length = samples_per_subject * num_subjects
        self._length = self.samples_per_subject * len(self.pairs)

    def __len__(self):
        return self._length

    def _sample_coord(self, shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        D, H, W = shape
        pd, ph, pw = self.patch_size
        if D < pd or H < ph or W < pw:
            # center-crop in smallest dimension if necessary
            sd = max((D - pd) // 2, 0)
            sh = max((H - ph) // 2, 0)
            sw = max((W - pw) // 2, 0)
            return sd, sh, sw
        sd = np.random.randint(0, D - pd + 1)
        sh = np.random.randint(0, H - ph + 1)
        sw = np.random.randint(0, W - pw + 1)
        return sd, sh, sw

    def __getitem__(self, idx):
        # map global index -> subject index (repeat each subject samples_per_subject times)
        subj_idx = idx // self.samples_per_subject
        hvol = self._high_vols[subj_idx]
        lvol = self._low_vols[subj_idx]

        D, H, W = hvol.shape
        sd, sh, sw = self._sample_coord((D, H, W))
        pd, ph, pw = self.patch_size

        h_patch = hvol[sd:sd + pd, sh:sh + ph, sw:sw + pw]
        l_patch = lvol[sd:sd + pd, sh:sh + ph, sw:sw + pw]

        # ensure correct shape (pad if volume smaller than patch)
        if h_patch.shape != (pd, ph, pw):
            h_full = np.zeros((pd, ph, pw), dtype=np.float32)
            l_full = np.zeros((pd, ph, pw), dtype=np.float32)
            h_full[: h_patch.shape[0], : h_patch.shape[1], : h_patch.shape[2]] = h_patch
            l_full[: l_patch.shape[0], : l_patch.shape[1], : l_patch.shape[2]] = l_patch
            h_patch, l_patch = h_full, l_full

        # add channel dim
        high = torch.from_numpy(h_patch[None, ...])  # (1, D, H, W)
        low = torch.from_numpy(l_patch[None, ...])

        return low, high

