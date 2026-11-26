"""Thesis figure: the system on the mouse and the signals at each processing stage.
(A) photo of the setup (thesis/mouse_setup.png), labelled; (B) 4 s of FILE, raw and after each offline filter, with
the R waves; the filtered ECG is smoothed for display with a Gaussian (sigma SIGMA_MS) and drawn through a cubic
spline, (C) the skin temperature over the same recording, single readings and a
Gaussian of sigma TEMP_SIGMA_S.

    py -3.13 thesis/fig_system_overview.py [START_S]      saves outputs/thesis/system_overview.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, plotting  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

PHOTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mouse_setup.png")
START, LENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0, 4.0
GREY = "#5f5e5a"
SIGMA_MS = 1.0        # display smoothing of the filtered ECG; keeps about 85 % of the R height (printed)
TEMP_SIGMA_S = 5.0    # display smoothing of the temperature

with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
fs, t = rec.fs_ecg, rec.t_ecg
ecg = filters.ecg_highpass(filters.notches(rec.ecg, fs), fs)
ecg_smooth = gaussian_filter1d(ecg, SIGMA_MS / 1000 * fs)
r = np.asarray(analysis.r_waves(rec.ecg, fs))
fp, tp = rec.fs_ppg, rec.t_ppg
light = filters.ppg_lowpass(rec.ir_nA, fp)
heart = filters.heart_band(light, fp)
breath = filters.breathing_band(light, fp)

plotting.figure_style()
fig = plt.figure(figsize=(6.3, 4.9))
gs = fig.add_gridspec(5, 2, width_ratios=[0.86, 1.0], left=0.075, right=0.985, top=0.955, bottom=0.085,
                      wspace=0.2, hspace=0.62)
left = gs[:, 0].subgridspec(2, 1, height_ratios=[2.75, 1.0], hspace=0.34)

# ---- A: photo with labels
ax = fig.add_subplot(left[0])
img = np.asarray(Image.open(PHOTO).convert("RGB"))
ax.imshow(img)
ax.set_axis_off()
h, w = img.shape[:2]
box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92)
labels = [((188, 118), (12, 22), "Casing with sensor board\n(optical and temperature\nsensors on the skin)"),
          ((262, 100), (238, 190), "ECGN\nright forepaw"),
          ((188, 318), (12, 248), "ECGP\nleft hind paw"),
          ((262, 330), (262, 248), "Reference\nright hind paw")]
for xy, xyt, text in labels:
    ax.annotate(text, xy=xy, xytext=xyt, fontsize=6.5, color=plotting.INK, va="top", bbox=box,
                arrowprops=dict(arrowstyle="-", color="white", lw=0.9, shrinkA=0, shrinkB=0))
ax.text(-0.09, 1.0, "A", transform=ax.transAxes, fontsize=10, fontweight="bold")

# ---- B: signals at each stage
k = (t >= START) & (t < START + LENGTH)
kp = (tp >= START) & (tp < START + LENGTH)
rk = r[(t[r] >= START) & (t[r] < START + LENGTH)]
rows = [(t[k], rec.ecg[k] / 1000, "Raw electrocardiogram", "mV", plotting.BLUE, False),
        (t[k], ecg_smooth[k] / 1000, "Notches at 50 and 150 Hz, 3 Hz high-pass; R waves", "mV", plotting.BLUE, True),
        (tp[kp], light[kp] / 1000, "Raw infrared light", "µA", plotting.ORANGE, False),
        (tp[kp], heart[kp], "Heart band, 4 to 11 Hz", "nA", plotting.ORANGE, False),
        (tp[kp], breath[kp], "Breathing band, 0.15 to 3.5 Hz", "nA", plotting.ORANGE, False)]
axes = []
for i, (x, y, title, unit, colour, marks) in enumerate(rows):
    a = fig.add_subplot(gs[i, 1], sharex=axes[0] if axes else None)
    if marks:                                   # smoothed ECG, drawn through a cubic spline
        spline = CubicSpline(x - START, y)
        fine = np.arange(0, LENGTH, 0.0005)
        a.plot(fine, spline(fine), color=colour, linewidth=0.7)
        a.plot(t[rk] - START, spline(t[rk] - START), "o", color=plotting.INK, markersize=2.2, markeredgewidth=0)
    else:
        a.plot(x - START, y, color=colour, linewidth=0.7)
    a.set_title(title, loc="left", fontsize=7, color=GREY, pad=2)
    a.set_ylabel(unit, fontsize=7, labelpad=2)
    a.tick_params(labelsize=6.5)
    a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    if i < len(rows) - 1:
        a.tick_params(labelbottom=False)
    axes.append(a)
axes[0].set_xlim(0, LENGTH)
axes[-1].set_xlabel("Time (s)", fontsize=7, labelpad=1)
axes[0].text(-0.17, 1.06, "B", transform=axes[0].transAxes, fontsize=10, fontweight="bold")

# ---- C: temperature over the recording
c = fig.add_subplot(left[1])
c.plot(rec.t_temp / 60, rec.temp_c, color="#b4b2a9", linewidth=0.5)
c.plot(rec.t_temp / 60, gaussian_filter1d(rec.temp_c, TEMP_SIGMA_S / np.median(np.diff(rec.t_temp)), mode="nearest"), color=plotting.INK, linewidth=0.9)
c.set_title("Skin temperature, whole recording", loc="left", fontsize=7, color=GREY, pad=2)
c.text(-0.13, 1.1, "C", transform=c.transAxes, fontsize=10, fontweight="bold")
c.set_ylabel("°C", fontsize=7, labelpad=2)
c.set_xlabel("Time (min)", fontsize=7, labelpad=1)
c.tick_params(labelsize=6.5)
c.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
plotting.save(fig, "system_overview", "thesis")
print("R height kept by the smoothing: %.0f %%" % (100 * np.median(ecg_smooth[r] / ecg[r])))
print("saved system_overview", "beats in window", len(rk), "temp %.1f-%.1f" % (rec.temp_c.min(), rec.temp_c.max()))
