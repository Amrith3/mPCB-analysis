"""Thesis figure: the spectrum of the ECG before and after each filter step (60 s of FILE).

(A) the 3 Hz high-pass, shown from 0 to 20 Hz, where it acts; (B) the 50 Hz notch; (C) the 150 Hz notch. Each panel
prints how much the filter removed: below 2 Hz, at 50 Hz or at 150 Hz.

    py -3.13 thesis/fig_ecg_spectrum_filters.py      saves outputs/thesis/ecg_spectrum_filters.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, plotting  # noqa: E402
from mpcb.plotting import AXIS, BLUE  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

RED = "tab:red"

plotting.figure_style()
plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.titleweight": "bold", "axes.titlelocation": "left"})
with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
fs, t = rec.fs_ecg, rec.t_ecg
ecg_mv = filters.notches(filters.ecg_highpass(rec.ecg, fs), fs) / 1000
r = analysis.r_waves(rec.ecg, fs)


def evenness(start):
    """How even the R waves are in the 5 s from start: smallest R height / median R height."""
    amp = ecg_mv[r[(t[r] >= start) & (t[r] < start + 5)]]
    return amp.min() / np.median(amp)


t0 = max(range(20, 640, 5), key=evenness)                     # the 60 s are centred on the most even 5 s
seg = (t >= t0 - 30) & (t < t0 + 30)
raw = rec.ecg[seg] - np.mean(rec.ecg[seg])
hp = filters.ecg_highpass(rec.ecg, fs)
n50 = filters.notch(hp, fs, 50)
n150 = filters.notch(n50, fs, 150)
steps = [("A  After the 3 Hz high-pass (0-20 Hz, where it acts)", raw, hp[seg], (0.2, 2), 7, "below 2 Hz", None),
         ("B  After the 50 Hz notch", hp[seg], n50[seg], (49.5, 50.5), 54, "at 50 Hz", 50),
         ("C  After the 150 Hz notch", n50[seg], n150[seg], (149.5, 150.5), 156, "at 150 Hz", 150)]
fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.4), layout="constrained")
for ax, (title, before, after, band, xt, where, line) in zip(axes, steps):
    fb, pb = welch(before, fs=fs, nperseg=int(8 * fs))
    fa, pa = welch(after, fs=fs, nperseg=int(8 * fs))
    inb = (fb >= band[0]) & (fb <= band[1])
    drop = 10 * np.log10(np.mean(pb[inb]) / np.mean(pa[inb]))
    ax.text(xt, 45, "%s: %.0f dB less" % (where, drop), fontsize=7, color=RED, va="center")
    ax.plot(fb, 10 * np.log10(pb), color=AXIS, linewidth=0.8, label="before this filter")
    ax.plot(fa, 10 * np.log10(pa), color=BLUE, linewidth=0.6, label="after this filter")
    if line is None:
        ax.set_xlim(0, 20)
        ax.set_xticks(range(0, 21, 2))
        ax.axvspan(0, 3, color=RED, alpha=0.08, linewidth=0)
    else:
        ax.set_xlim(0, fs / 2)
        ax.set_xticks(range(0, 251, 25))
        ax.axvline(line, color=RED, linewidth=0.8, linestyle=":")
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB)")
    print("%s: %.0f dB less" % (where, drop))
axes[0].legend(loc="lower right", fontsize=7)
plotting.save(fig, "ecg_spectrum_filters", "thesis")
print("saved ecg_spectrum_filters; 60 s from %.0f s" % (t0 - 30))
