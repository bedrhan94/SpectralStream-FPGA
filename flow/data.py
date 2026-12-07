import math
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CIFAR_DIR = Path(__file__).resolve().parent.parent / "data" / "cifar-10-batches-py"
VAL_SIZE = 5000
VAL_SPLIT_SEED = 0  # fixed across training seeds so every run sees the same val set


def _unpickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="bytes")


def load_cifar10(device="cpu"):
    """
    Returns uint8 NCHW tensors (raw 0..255 pixels, no normalization — same as the
    MLPerf Tiny reference, so the FPGA input is plain uint8).

    splits: train (45k), val (5k, carved from the official train set), test (10k)
    """
    xs, ys = [], []
    for i in range(1, 6):
        d = _unpickle(CIFAR_DIR / f"data_batch_{i}")
        xs.append(d[b"data"])
        ys.extend(d[b"labels"])
    x_train = np.concatenate(xs).reshape(-1, 3, 32, 32)
    y_train = np.array(ys, dtype=np.int64)

    d = _unpickle(CIFAR_DIR / "test_batch")
    x_test = d[b"data"].reshape(-1, 3, 32, 32)
    y_test = np.array(d[b"labels"], dtype=np.int64)

    perm = np.random.default_rng(VAL_SPLIT_SEED).permutation(len(x_train))
    val_idx, tr_idx = perm[:VAL_SIZE], perm[VAL_SIZE:]

    def t(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(device)

    return {
        "train": (t(x_train[tr_idx]), t(y_train[tr_idx])),
        "val": (t(x_train[val_idx]), t(y_train[val_idx])),
        "test": (t(x_test), t(y_test)),
    }


def augment(x, max_rot_deg=15.0, max_shift=0.1):
    """
    GPU batch augmentation matching the MLPerf Tiny ImageDataGenerator:
    rotation ±15°, width/height shift ±10%, horizontal flip, bilinear, nearest-edge fill.
    x: float NCHW
    """
    n = x.shape[0]
    dev = x.device

    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    ang = (torch.rand(n, device=dev) * 2 - 1) * math.radians(max_rot_deg)
    # affine_grid works in normalized coords [-1, 1]; a shift of 10% of the width is 0.2 there
    tx = (torch.rand(n, device=dev) * 2 - 1) * max_shift * 2
    ty = (torch.rand(n, device=dev) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos, -sin, tx], 1),
        torch.stack([sin, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
