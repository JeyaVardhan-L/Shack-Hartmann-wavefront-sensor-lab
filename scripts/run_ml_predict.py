"""Train the linear and CNN predictors and compare controllers in the closed loop.

Usage: python scripts/run_ml_predict.py   (needs PyTorch; a few minutes on a laptop CPU)
Writes docs/figures/08_predictive_control.png and prints the table used in lesson 08.
"""

import time
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shwfs_lab import ao_loop as A
from shwfs_lab.config import SystemConfig
from shwfs_lab.ml import predictor as P

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
CFG = SystemConfig(r0=0.12, L0=25.0)
LATENCY = 2


def evaluate(system, make_controller, wind, noise, seed=500, frames=400):
    """Mean Strehl and RMS [nm] after start-up over three unseen wind directions.

    `make_controller(speed, direction)` returns (controller, integrator gain).
    """
    s, r = [], []
    for i, wdir in enumerate((0.4, 2.3, 4.4)):
        cfg = CFG.with_(wind_speed=wind, wind_dir=wdir)
        loop = A.LoopConfig(gain=0.7, latency=LATENCY, slope_noise_px=noise, strehl_every=8)
        from shwfs_lab.turbulence import frozen_flow_series
        geom = system[0]
        phases = frozen_flow_series(geom.n_pix, geom.delta, frames, cfg.dt, cfg.r0, cfg.L0,
                                    wind_speed=wind, wind_dir=wdir, seed=seed + i)
        ctrl, gain = make_controller(wind, wdir)
        res = A.run_loop(cfg, A.LoopConfig(**{**loop.__dict__, "gain": gain}), phases,
                         system=system, controller=ctrl, seed=seed + i)
        s.append(np.nanmean(res.strehl[40:]))
        r.append(res.rms_nm[40:].mean())
    return float(np.mean(s)), float(np.mean(r))


def main() -> None:
    system = A.build_system(CFG)
    proj = P.projector(system)
    t = time.time()
    seqs = P.pol_sequences(CFG, system, n_seq=40, n_frames=200, seed=1)
    x, y = P.make_pairs(seqs, LATENCY)
    print(f"{len(x)} training pairs in {time.time() - t:.0f} s")
    t = time.time()
    linear = P.LinearPredictor(x, y)
    print(f"linear fit {time.time() - t:.0f} s")
    t = time.time()
    cnn = P.CNNPredictor(system[1], x, y, verbose=True)
    print(f"CNN training {time.time() - t:.0f} s")

    # ablation: the same network without activations = one shared LINEAR filter
    conv_linear = P.CNNPredictor(system[1], x, y, nonlinear=False)

    def integrator(g):
        return lambda v, d: (None, g)

    def pol(pred, alpha):
        return lambda v, d: (P.PredictiveController(proj, pred, alpha), 0.5)

    @cache
    def fitted(v, d):
        seqs = P.pol_sequences(CFG, system, n_seq=4, n_frames=250, seed=7, wind=(v, d))
        return P.LinearPredictor(*P.make_pairs(seqs, LATENCY), ridge=0.03)

    def per_wind(alpha):
        return lambda v, d: (P.PredictiveController(proj, fitted(v, d), alpha), 0.5)

    # tune the one free knob of each controller on a separate seed
    tuned = {}
    for name, options in {
        "integrator": [(g, integrator(g)) for g in (0.5, 0.7, 0.9)],
        "no prediction": [(a, pol(None, a)) for a in (0.6, 0.8, 1.0)],
        "linear, all winds": [(a, pol(linear, a)) for a in (0.6, 0.8, 1.0)],
        "linear, this wind": [(a, per_wind(a)) for a in (0.8, 1.0)],
        "linear conv": [(a, pol(conv_linear, a)) for a in (0.6, 0.8, 1.0)],
        "CNN predictor": [(a, pol(cnn, a)) for a in (0.6, 0.8, 1.0)],
    }.items():
        scores = [evaluate(system, mk, 15.0, 0.02, seed=900, frames=200)[1] for _, mk in options]
        knob, mk = options[int(np.argmin(scores))]
        tuned[name] = mk
        print(f"{name}: best knob {knob}")

    cases = [(5.0, 0.02), (10.0, 0.02), (20.0, 0.02), (30.0, 0.02), (20.0, 0.1)]
    table = {n: [evaluate(system, mk, v, noise) for v, noise in cases] for n, mk in tuned.items()}
    print("Strehl / rms nm for (wind m/s, noise px):", cases)
    for n, row in table.items():
        print(f"{n:18s}" + "  ".join(f"{s:.3f}/{r:5.1f}" for s, r in row))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    xpos = np.arange(len(cases))
    for i, (n, row) in enumerate(table.items()):
        ax.bar(xpos + (i - 2.5) * 0.135, [s for s, _ in row], 0.135, label=n)
    ax.set_xticks(xpos, [f"{v:.0f} m/s\nnoise {noise} px" for v, noise in cases])
    ax.set_ylabel("Strehl ratio")
    ax.set_title("Controllers with 2 frames latency (r0 = 12 cm)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "08_predictive_control.png", dpi=120)


if __name__ == "__main__":
    main()
