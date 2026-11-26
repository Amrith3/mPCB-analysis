"""Thesis figure: the ECG of Mouse 1 at 1 % isoflurane in Lead II, gelled Ag/AgCl electrodes (run 1) and
copper plates (run 2). Notches at 50 Hz and its harmonics, 3 Hz high-pass, the 1.5 s stretch with the median
peak-to-peak, Gaussian display smoothing (sigma 0.5 ms) through a cubic spline.

    py -3.13 thesis/fig_electrode_types.py      saves outputs/thesis/electrode_types.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import filters, plotting  # noqa: E402
from mpcb.recording import Recording  # noqa: E402

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PANELS = [(os.path.join(D, r"mouse_isoflurane_20261022\mouse_30g\mice_anest_20261022_144328.csv"), None,
           "Gelled Ag/AgCl, run 1"),
          (os.path.join(D, r"mouse_isoflurane_20261026\mouse_30g\mice_anest_20261026_142644.csv"), 240,
           "Copper plates, run 2")]
SIGMA_MS = 0.5

plotting.figure_style()
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.0), layout="constrained", sharey=True)
for i, (path, until, title) in enumerate(PANELS):
    with contextlib.redirect_stdout(io.StringIO()):
        r = Recording(path)
    fs, t = r.fs_ecg, r.t_ecg
    x = filters.ecg_highpass(filters.notches(r.ecg, fs, filters.MAINS_HZ), fs)
    n = int(1.5 * fs)
    last = len(x) - n - int(2 * fs) if until is None else int(until * fs)
    starts = np.arange(int(2 * fs), last, n)
    size = np.array([np.ptp(x[k:k + n]) for k in starts])
    k0 = starts[np.argsort(size)[len(size) // 2]]
    k = (t >= t[k0] - 0.05) & (t < t[k0] + 1.55)
    y = gaussian_filter1d(x, SIGMA_MS / 1000 * fs)[k]
    fine = np.arange(0, 1.5, 0.0005)
    ax = axs[i]
    ax.plot(fine, CubicSpline(t[k] - t[k0], y)(fine), linewidth=0.8, color=plotting.BLUE)
    ax.set_xlim(0, 1.5)
    ax.set_title(title, loc="left", color=plotting.INK_2)
    ax.set_xlabel("Time (s)")
    if i == 0:
        ax.set_ylabel("ECG (µV)")
    plotting.letter(ax, "AB"[i])
    print(title, "stretch at %.1f s, median peak-to-peak %.0f µV" % (t[k0], np.median(size)))
plotting.save(fig, "electrode_types", "thesis")
print("saved electrode_types")
