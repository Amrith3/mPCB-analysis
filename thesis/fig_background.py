"""Thesis figure for the background chapter, drawn from formulas (no recordings):
Figure 2.3, the gain of Butterworth low-pass filters of order 1 to 5.

    py -3.13 thesis/fig_background.py      saves outputs/thesis/butterworth_gain.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting  # noqa: E402

plotting.figure_style()

# ---- Figure 2.3: |H(f)|^2 = 1 / (1 + (f/fc)^2n), Equation 2.4 of the thesis
f = np.logspace(-1, 1, 400)            # frequency relative to the corner frequency
fig, ax = plt.subplots(figsize=(5.0, 3.0))
for n in range(1, 6):
    gain = -10 * np.log10(1 + f ** (2 * n))
    used = n == 4
    ax.semilogx(f, gain, color=plotting.BLUE if used else plotting.AXIS, lw=1.6 if used else 0.9)
    if n <= 2:                                                   # label at the right edge
        ax.text(10.8, -20 * n, f"n = {n}", fontsize=7, va="center", color=plotting.INK_2)
    else:                                                        # label just left of the line at -55 dB
        ax.text(10 ** (55 / (20 * n)) / 1.05, -55, f"n = {n}", fontsize=7, va="center", ha="right",
                color=plotting.BLUE if used else plotting.INK_2)
ax.axhline(-3, color=plotting.INK_2, lw=0.6, ls=":")
ax.text(0.105, -2.2, "−3 dB", fontsize=7, color=plotting.INK_2)
ax.set_xlim(0.1, 13)
ax.set_ylim(-60, 5)
ax.set_xlabel("Frequency / corner frequency")
ax.set_ylabel("Gain (dB)")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(plotting.plain))
fig.tight_layout()
plotting.save(fig, "butterworth_gain", "thesis")

# check: 3 dB down at the corner, and 20n dB per decade far above it
assert abs(-10 * np.log10(2) + 3.01) < 0.01
assert abs(-10 * np.log10(1 + 100.0 ** 4) + 10 * np.log10(1 + 10.0 ** 4) + 40) < 0.1   # order 2: 40 dB/decade
print("saved butterworth_gain")
