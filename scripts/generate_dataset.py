"""Generate the ML training / test sets into the git-ignored data/ folder.

Usage: python scripts/generate_dataset.py [n_train] [n_test]     (defaults 8000 / 1000)
Takes about 0.08 s per sample per core; samples are built in parallel chunks of 500.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shwfs_lab.config import SystemConfig
from shwfs_lab.ml.dataset import Dataset, build_dataset

DATA = Path(__file__).resolve().parents[1] / "data"
CFG = SystemConfig(r0=0.1, L0=25.0)


def _chunk(args):
    n, seed = args
    return build_dataset(CFG, n, seed=seed)


def make(n: int, seed0: int, name: str) -> None:
    jobs = [(min(500, n - i), seed0 + i) for i in range(0, n, 500)]
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_chunk, jobs))
    ds = Dataset(*(np.concatenate([getattr(p, f) for p in parts])
                   for f in ("slopes", "log_photons", "coeffs")), parts[0].valid)
    DATA.mkdir(exist_ok=True)
    ds.save(str(DATA / f"{name}.npz"))
    print(name, ds.slopes.shape)


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    make(n_train, 1000, "train")
    make(n_test, 900_000, "test")  # seeds far from the training ones
