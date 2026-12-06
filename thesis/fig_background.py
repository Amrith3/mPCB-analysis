"""Thesis figure for the theoretical background, from simulated signals only (no recording):
  beat_averaging  (A) a simulated beat in noise, single and averaged over 10, 100 and 1000 beats;
                  (B) the SNR gain against N, with 10 log10 N (Eq. 2.5).

    py -3.13 thesis/fig_background.py      saves outputs/thesis/<name>.png and .pdf, prints the checks
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting  # noqa: E402
from mpcb.plotting import INK, INK_2, ORANGE  # noqa: E402

plotting.figure_style()
rng = np.random.default_rng(1)
W = 6.3   # inches, full text width

# ---- averaging ----------------------------------------------------------------------------------------
FS = 512.0
tb = np.arange(-0.04, 0.06, 1 / FS)
beat = (np.exp(-0.5 * ((tb + 0.03) / 0.004) ** 2) * 0.1 + np.exp(-0.5 * (tb / 0.0025) ** 2)
        - 0.25 * np.exp(-0.5 * ((tb - 0.008) / 0.003) ** 2))
noise_sd = 1.0
beats = beat + noise_sd * rng.standard_normal((1000, tb.size))
snr = lambda avg: 10 * np.log10(np.mean(beat ** 2) / np.mean((avg - beat) ** 2))   # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
for i, n in enumerate((1, 10, 100, 1000)):
    ax[0].plot(tb * 1000, beats[:n].mean(0) - 2.2 * i, color=INK if n < 1000 else ORANGE, lw=0.8)
    ax[0].text(62, -2.2 * i, f"N = {n}", va="center", fontsize=7, color=INK_2)
ax[0].set(xlabel="Time from R (ms)", yticks=[], xlim=(-40, 75))
ax[0].grid(False); ax[0].spines["left"].set_visible(False)
N = np.unique(np.logspace(0, 3, 25).astype(int))
gain = [snr(beats[:n].mean(0)) - snr(beats[0]) for n in N]
ax[1].semilogx(N, 10 * np.log10(N), color=INK_2, lw=0.8, label="10 log$_{10}$ N")
ax[1].semilogx(N, gain, "o", color=ORANGE, ms=3, label="simulated")
ax[1].set(xlabel="Number of beats N", ylabel="SNR gain (dB)")
ax[1].legend(loc="upper left")
plotting.letter(ax[0], "A"); plotting.letter(ax[1], "B")
fig.tight_layout(); plotting.save(fig, "beat_averaging", "thesis"); plt.close(fig)
print(f"averaging: single-beat SNR {snr(beats[0]):.1f} dB, gain at N=1000 {gain[-1]:.1f} dB (theory 30.0)")
