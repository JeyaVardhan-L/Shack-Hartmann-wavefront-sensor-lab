"""Figures for lesson 06: differential slope variance vs model, and r0 estimator accuracy."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_characterize import synth_slopes  # noqa: E402

from shwfs_lab import characterize as Ch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def main() -> None:
    cases = [(0.06, 10.0), (0.10, 25.0), (0.15, np.inf), (0.10, 5.0)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    rows = []
    for k, (r0, L0) in enumerate(cases):
        cfg, g, gx, gy, co = synth_slopes(r0, L0, 80, seed=10 + k)
        d = cfg.subap_size
        seps = (2, 3, 4, 6, 8, 10)
        var = Ch.differential_slope_variances(gx, gy, g.valid, seps)
        if k == 1:
            m = np.array(seps) * d
            axes[0].plot(m, var["long"], "o", label="measured, longitudinal")
            axes[0].plot(m, var["trans"], "s", label="measured, transverse")
            for kind, ls in (("long", "-"), ("trans", "--")):
                axes[0].plot(m, Ch.slope_difference_model(m, d, L0, kind) * r0 ** (-5 / 3), ls,
                             color="k", label=f"model ({kind}), r0=0.10, L0=25")
            axes[0].set_xlabel("lenslet separation [m]")
            axes[0].set_ylabel("differential slope variance [(rad/m)$^2$]")
            axes[0].legend(fontsize=8)
            axes[0].set_title("Slope structure: measurement vs exact model")
        dimm = Ch.r0_dimm(var, d, cfg.wavelength)
        fit, _ = Ch.r0_l0_from_slopes(var, d, False, L0)
        zer = Ch.r0_from_zernike(co, cfg.D, L0=L0)
        rows.append((r0, L0, dimm, fit, zer))
    x = np.arange(len(rows))
    for off, name, idx in ((-0.27, "DIMM formula", 2), (0.0, "slope-variance fit", 3),
                           (0.27, "Zernike variances", 4)):
        axes[1].bar(x + off, [r[idx] / r[0] for r in rows], 0.25, label=name)
    axes[1].axhline(1, color="k", lw=1)
    axes[1].set_xticks(x, [f"r0={r[0]}\nL0={r[1]}" for r in rows])
    axes[1].set_ylabel("estimated r0 / true r0")
    axes[1].set_ylim(0.8, 1.3)
    axes[1].legend()
    axes[1].set_title("r0 estimators (80 independent screens)")
    fig.tight_layout()
    fig.savefig(OUT / "06_r0_estimators.png", dpi=130)
    print("r0 true, L0, dimm, fit, zernike")
    for r in rows:
        print(r[0], r[1], *(round(v, 4) for v in r[2:]))


if __name__ == "__main__":
    main()
