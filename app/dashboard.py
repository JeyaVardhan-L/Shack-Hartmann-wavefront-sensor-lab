"""Interactive dashboard:  streamlit run app/dashboard.py   (pip install -r requirements-app.txt)"""

import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from shwfs_lab import demo
from shwfs_lab import temporal as Tp
from shwfs_lab.config import SystemConfig

N_FRAMES = 60

st.set_page_config(page_title="Shack-Hartmann AO lab", layout="wide")
st.title("Shack-Hartmann wavefront sensor lab")

with st.sidebar:
    st.header("Atmosphere")
    r0 = st.slider("r0 at 500 nm [cm]", 5, 30, 12) / 100
    wind = st.slider("wind speed [m/s]", 0, 30, 10)
    wind_dir = st.slider("wind direction [deg]", 0, 350, 0, step=10)
    st.header("Sensor")
    photons = st.select_slider("photons per lenslet", [30, 100, 300, 1000, 3000], 1000)
    read_noise = st.slider("read noise [e-]", 0.0, 5.0, 1.0, 0.5)
    method = st.selectbox("reconstructor (display panel)", demo.RECONSTRUCTORS)
    st.header("Control loop")
    closed = st.toggle("loop closed", True)
    gain = st.slider("integrator gain", 0.05, 0.95, 0.5, 0.05)
    latency = st.radio("latency [frames]", [1, 2], index=1, horizontal=True)

cfg = SystemConfig(r0=r0, L0=25.0, wind_speed=float(wind), wind_dir=float(np.radians(wind_dir)),
                   photons_per_subap=float(photons), read_noise=read_noise, background=0.0)


@st.cache_data(show_spinner="Simulating the loop ...", max_entries=8)
def simulate(cfg, gain, latency, closed):
    return demo.run_demo(cfg, gain, latency, N_FRAMES, closed)


run = simulate(cfg, gain, latency, closed)
frame = st.slider("frame [ms]", 0, N_FRAMES - 1, N_FRAMES // 2)
play = st.button("Play from this frame")


def panel(ax, img, title, **kw):
    ax.imshow(img, origin="lower", **kw)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def draw(k):
    view = demo.frame_view(cfg, run["residual"][k], method, seed=k)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    turb = run["turbulence"][k]
    lim = float(np.abs(turb).max()) or 1.0
    res_lim = float(np.nanmax(np.abs(view["wavefront"]))) or 1.0
    panel(axes[0, 0], turb, "incoming wavefront [rad]", cmap="RdBu_r", vmin=-lim, vmax=lim)
    panel(axes[0, 1], view["detector"], "sensor image (after the DM)", cmap="gray")
    panel(axes[0, 2], view["wavefront"], f"reconstructed residual [rad], {method}",
          cmap="RdBu_r", vmin=-res_lim, vmax=res_lim)
    cmd = demo.command_map(cfg, run["commands"][k])
    cmd_lim = float(np.abs(run["commands"]).max()) or 1.0  # one scale for the whole run
    panel(axes[1, 0], cmd, f"DM commands [stroke], scale +/-{cmd_lim:.2f}",
          cmap="PuOr", vmin=-cmd_lim, vmax=cmd_lim)
    psf = view["psf"]
    c, h = psf.shape[0] // 2, 48
    panel(axes[1, 1], np.log10(np.maximum(psf[c - h : c + h, c - h : c + h], 1e-4)),
          "PSF (log)", cmap="inferno", vmin=-4, vmax=0)
    ax = axes[1, 2]
    ax.plot(run["strehl_open"], label="no correction")
    ax.plot(run["strehl"], label="with DM")
    ax.axvline(k, color="k", lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_title("Strehl ratio", fontsize=10)
    ax.set_xlabel("frame")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def show(k, slot):
    with slot.container():
        a, b, c = st.columns(3)
        a.metric("Strehl", f"{run['strehl'][k]:.2f}",
                 f"{run['strehl'][k] - run['strehl_open'][k]:+.2f} vs no correction")
        b.metric("residual RMS [nm]", f"{run['rms_nm'][k]:.0f}")
        v = max(wind, 0.1)
        c.metric("Greenwood frequency [Hz]", f"{Tp.greenwood_frequency(r0, v):.0f}")
        fig = draw(k)
        st.pyplot(fig)
        plt.close(fig)


slot = st.empty()
if play:
    for k in range(frame, N_FRAMES, 2):
        show(k, slot)
        time.sleep(0.05)
else:
    show(frame, slot)

st.caption("The control loop uses the DM command matrix on full spot images (thresholded CoG). "
           "The reconstructor choice only changes the 'reconstructed residual' panel. "
           "All data is simulated; to load a recording see docs/data-format.md.")
