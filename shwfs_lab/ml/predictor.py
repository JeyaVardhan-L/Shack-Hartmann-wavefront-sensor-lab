"""Predictive control: forecast the turbulence `latency` frames ahead to cancel servo lag.

Pseudo open loop (POL): with a measured residual e_k = C s_k and the command u_k that was on the DM
during that exposure, the open-loop disturbance in command space is
    t_k = e_k - P u_k,        P = C D   (D = slopes per unit command),
and the ideal command `latency` frames later is  u = -t_{k+L}. A predictor forecasts t_{k+L}
from t_k, t_{k-1}, ..., t_{k-H+1}. Both predictors learn the CHANGE t_{k+L} - t_k, so doing
nothing (zero output) is the plain "use the latest measurement" controller.
"""

from __future__ import annotations

import numpy as np

from shwfs_lab import dm as D
from shwfs_lab import wfs
from shwfs_lab.reconstruct import slope_vector
from shwfs_lab.turbulence import frozen_flow_series

HISTORY = 4


def projector(system) -> np.ndarray:
    """P = C D: the part of a command that the sensor + command matrix can see."""
    geom, dm, cmat = system
    return cmat @ D.slope_response(dm, geom)


def pol_sequences(cfg, system, n_seq: int, n_frames: int, seed: int = 0,
                  wind: tuple[float, float] | None = None):
    """Open-loop disturbance t_k (command space) for random winds and noise levels.

    Returns a list of (n_frames, n_act) arrays. Wind speed 5-25 m/s, any direction,
    r0 0.08-0.16 m, slope noise 0.01-0.1 px rms. `wind` = (speed, direction) fixes the wind
    instead, for a predictor tuned to one condition.
    """
    geom, _, cmat = system
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_seq):
        phases = frozen_flow_series(
            geom.n_pix, geom.delta, n_frames, cfg.dt, rng.uniform(0.08, 0.16), cfg.L0,
            wind_speed=wind[0] if wind else rng.uniform(5, 25),
            wind_dir=wind[1] if wind else rng.uniform(0, 2 * np.pi), seed=rng)
        sigma = rng.uniform(0.01, 0.1) / geom.gradient_to_shift
        seq = []
        for ph in phases:
            s = slope_vector(*wfs.mean_gradient(ph, geom), geom)
            seq.append(cmat @ (s + rng.normal(0, sigma, s.shape)))
        out.append(np.array(seq))
    return out


def make_pairs(seqs, latency: int = 2, history: int = HISTORY):
    """X (n, history, n_act) newest first, Y (n, n_act) = t_{k+latency} - t_k."""
    xs, ys = [], []
    for t in seqs:
        for k in range(history - 1, len(t) - latency):
            xs.append(t[k - history + 1 : k + 1][::-1])
            ys.append(t[k + latency] - t[k])
    return np.array(xs, np.float32), np.array(ys, np.float32)


class LinearPredictor:
    """Ridge regression from the whole (history x actuators) vector to the change."""

    def __init__(self, x: np.ndarray, y: np.ndarray, ridge: float = 1e-3):
        # differences to the newest frame: small numbers, well-conditioned
        f = self._features(x)
        gram = f.T @ f
        lam = ridge * np.trace(gram) / len(gram)
        self.w = np.linalg.solve(gram + lam * np.eye(len(gram)), f.T @ y.astype(float))

    @staticmethod
    def _features(x):
        d = x[:, :-1] - x[:, 1:]
        return d.reshape(len(x), -1).astype(float)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._features(x) @ self.w


def actuator_index(dm) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of every active actuator on the square n_act_side grid."""
    ij = np.rint(dm.xy / dm.pitch + (dm.n_act_side - 1) / 2).astype(int)
    return ij[:, 1], ij[:, 0]


class CNNPredictor:
    """Small convolutional net on the actuator grid.

    Frozen flow is a translation, the same everywhere on the grid, which is what a convolution
    with shared weights can represent. Input channels: the last differences t_k - t_{k-1}, ...
    plus the actuator mask; output: the change at each actuator.
    """

    def __init__(self, dm, x: np.ndarray, y: np.ndarray, epochs: int = 25, batch: int = 64,
                 lr: float = 3e-3, width: int = 24, seed: int = 0, verbose: bool = False,
                 nonlinear: bool = True):
        import torch
        from torch import nn

        torch.manual_seed(seed)
        self.rows, self.cols = actuator_index(dm)
        self.side = dm.n_act_side
        self.scale = float(np.std(x[:, 0] - x[:, 1])) or 1.0
        act = nn.GELU if nonlinear else nn.Identity  # Identity: a purely LINEAR shared filter
        layers = [nn.Conv2d(x.shape[1], width, 5, padding=2), act()]
        for _ in range(2):
            layers += [nn.Conv2d(width, width, 5, padding=2), act()]
        layers += [nn.Conv2d(width, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)
        xt = self._grid(x)
        yt = torch.from_numpy(y / self.scale)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        steps = epochs * ((len(x) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        for ep in range(epochs):
            perm = torch.randperm(len(x))
            total = 0.0
            for i in range(0, len(x), batch):
                idx = perm[i : i + batch]
                out = self.net(xt[idx])[:, 0, self.rows, self.cols]
                loss = nn.functional.mse_loss(out, yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            if verbose and ep % 5 == 4:
                print(f"  epoch {ep + 1}: mse {total / len(x):.3f}")

    def _grid(self, x: np.ndarray):
        import torch

        n, h = x.shape[:2]
        g = np.zeros((n, h, self.side, self.side), np.float32)
        g[:, : h - 1, self.rows, self.cols] = (x[:, :-1] - x[:, 1:]) / self.scale
        g[:, h - 1, self.rows, self.cols] = 1.0
        return torch.from_numpy(g)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            out = self.net(self._grid(x))[:, 0, self.rows, self.cols]
        return out.numpy() * self.scale


class PredictiveController:
    """`controller` for `ao_loop.run_loop`: u <- u + alpha (-(prediction of t_{k+L}) - u).

    `predictor=None` means no forecast (prediction = latest t).
    """

    def __init__(self, proj: np.ndarray, predictor=None, alpha: float = 0.8,
                 history: int = HISTORY):
        self.proj, self.predictor, self.alpha, self.history = proj, predictor, alpha, history
        self.past: list[np.ndarray] = []
        self.u = np.zeros(len(proj))

    def __call__(self, measured: np.ndarray, applied: np.ndarray) -> np.ndarray:
        t = measured - self.proj @ applied
        self.past = [t, *self.past][: self.history]  # newest first
        target = t
        if self.predictor is not None and len(self.past) == self.history:
            target = t + self.predictor(np.array(self.past, np.float32)[None])[0]
        self.u = np.clip(self.u + self.alpha * (-target - self.u), -1.0, 1.0)
        return self.u.copy()
