"""A small CNN that maps a slope map to Zernike coefficients (CPU-friendly, ~100k parameters).

Input channels (each 16 x 16 over the lenslet grid):
  0, 1: x and y spot shifts [px] (0 for unused lenslets)
  2   : valid-lenslet mask
  3   : log(photons per lenslet), constant over the map -- the flux is known in a real sensor,
        and it tells the net how much to trust the slopes.
Output: N_MODES Zernike coefficients [rad]. Loss: plain MSE in rad^2, i.e. exactly the squared
wavefront error we care about (orthonormal modes).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from shwfs_lab.ml.dataset import N_MODES, Dataset


def to_tensor(ds: Dataset) -> torch.Tensor:
    """Dataset -> (n, 4, n_sub, n_sub) float32 network input."""
    n, _, h, w = ds.slopes.shape
    mask = np.broadcast_to(ds.valid.astype(np.float32), (n, 1, h, w))
    logp = np.broadcast_to(((ds.log_photons - 5.0) / 2.0)[:, None, None, None], (n, 1, h, w))
    return torch.from_numpy(np.concatenate([ds.slopes, mask, logp], axis=1).astype(np.float32))


class SlopeNet(nn.Module):
    def __init__(self, n_modes: int = N_MODES, n_sub: int = 16, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),  # 8 x 8
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU(),  # 4 x 4
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(2 * width * (n_sub // 4) ** 2, 256), nn.GELU(),
            nn.Linear(256, n_modes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def train(train_ds: Dataset, epochs: int = 40, batch: int = 128, lr: float = 2e-3,
          val_ds: Dataset | None = None, seed: int = 0, verbose: bool = True) -> SlopeNet:
    """Adam + cosine learning-rate decay; returns the trained network (CPU)."""
    torch.manual_seed(seed)
    x, y = to_tensor(train_ds), torch.from_numpy(train_ds.coeffs)
    net = SlopeNet(n_sub=x.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps = epochs * ((len(x) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), batch):
            idx = perm[i : i + batch]
            loss = nn.functional.mse_loss(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        if verbose and (ep % 5 == 4 or ep == epochs - 1):
            msg = f"epoch {ep + 1:3d} train rms {np.sqrt(total / len(x)):.3f} rad"
            if val_ds is not None:
                err = predict(net, val_ds) - val_ds.coeffs
                msg += f"  val rms {np.sqrt((err**2).sum(1).mean()):.3f} rad"
            print(msg)
    return net


@torch.no_grad()
def predict(net: SlopeNet, ds: Dataset) -> np.ndarray:
    """Zernike coefficients [rad], shape (n, N_MODES)."""
    net.eval()
    return net(to_tensor(ds)).numpy()


def inference_time(net: SlopeNet, ds: Dataset, repeats: int = 200) -> float:
    """Mean seconds to reconstruct ONE frame (batch of 1) on the CPU."""
    one = to_tensor(ds)[:1]
    net.eval()
    with torch.no_grad():
        for _ in range(10):
            net(one)
        t = time.perf_counter()
        for _ in range(repeats):
            net(one)
    return (time.perf_counter() - t) / repeats
