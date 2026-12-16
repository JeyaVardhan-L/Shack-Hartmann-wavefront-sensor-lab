"""Train the slope->Zernike CNN and compare with the classical and ridge reconstructors.

Needs data/train.npz and data/test.npz (python scripts/generate_dataset.py) and PyTorch.
Writes data/slopenet.pt (ignored by git) and docs/figures/08_ml_vs_linear.png.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from shwfs_lab.config import SystemConfig
from shwfs_lab.ml import baselines as B
from shwfs_lab.ml import model as Mdl
from shwfs_lab.ml.dataset import Dataset

ROOT = Path(__file__).resolve().parents[1]
CFG = SystemConfig(r0=0.1, L0=25.0)


def rms(pred, truth, sel=slice(None)):
    return float(np.sqrt(((pred[sel] - truth[sel]) ** 2).sum(1).mean()))


def main(epochs: int = 40) -> None:
    train, test = Dataset.load(ROOT / "data/train.npz"), Dataset.load(ROOT / "data/test.npz")
    t = time.time()
    net = Mdl.train(train, epochs=epochs, val_ds=test)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"training time {time.time() - t:.0f} s, parameters {n_par}")
    torch.save(net.state_dict(), ROOT / "data/slopenet.pt")

    preds = {
        "classical modal (pinv)": B.modal_baseline(CFG, test),
        "ridge (empirical Wiener)": B.RidgeBank(train).predict(test),
        "CNN": Mdl.predict(net, test),
    }
    truth = test.coeffs
    photons = np.exp(test.log_photons)
    edges = [30, 60, 120, 250, 500, 1000, 3000]
    pairs = zip(edges[:-1], edges[1:], strict=True)
    sel_bins = [(photons >= lo) & (photons < hi) for lo, hi in pairs]
    centres = np.sqrt(np.array(edges[:-1]) * np.array(edges[1:]))
    print(f"no correction (rms of the 20 true modes): {rms(np.zeros_like(truth), truth):.3f} rad")
    print("photons/lenslet: " + " ".join(f"{c:7.0f}" for c in centres) + "   all")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, p in preds.items():
        row = [rms(p, truth, s) for s in sel_bins]
        print(f"{name:26s}" + " ".join(f"{r:7.3f}" for r in row) + f"  {rms(p, truth):6.3f}")
        ax.plot(centres, row, "o-", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("photons per lenslet")
    ax.set_ylabel("coefficient error, 20 modes [rad rms]")
    ax.set_title("Slopes to Zernike: classical vs ridge vs CNN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/08_ml_vs_linear.png", dpi=120)

    # inference time: one frame
    from shwfs_lab import reconstruct as R
    from shwfs_lab import wfs
    from shwfs_lab.ml.dataset import N_MODES
    geom = wfs.make_geometry(CFG)
    recon = R.modal_reconstructor(R.interaction_matrix(geom, N_MODES), 0.05)
    s = B.flat_slopes(test)[:1] / geom.gradient_to_shift
    t = time.perf_counter()
    for _ in range(2000):
        s @ recon.T
    t_lin = (time.perf_counter() - t) / 2000
    t_cnn = Mdl.inference_time(net, test)
    print(f"inference per frame: matrix {t_lin * 1e6:.1f} us, CNN {t_cnn * 1e6:.0f} us")


if __name__ == "__main__":
    main()
