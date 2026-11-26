"""Thesis figure: the infrared PPG of FILE.

(A) 6 s filtered to 0.1-15 Hz around the largest breath: heartbeats on the slower breathing; (B) amplitude spectrum
of 60 s of the raw light with the breathing peak, the heart-rate peak and its harmonics; (C) the light averaged on the
ECG R waves (median, -150 to 150 ms).

    py -3.13 thesis/fig_ppg_heart_breath.py      saves outputs/thesis/ppg_heart_breath.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.signal import butter, find_peaks, sosfiltfilt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, plotting  # noqa: E402
from mpcb.plotting import AXIS, BLUE, INK_2, ORANGE  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

plotting.figure_style()
plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.titleweight": "bold", "axes.titlelocation": "left"})
with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
t = rec.t_ecg
r = analysis.r_waves(rec.ecg, rec.fs_ecg)
ir, fp, tp = rec.ir_nA, rec.fs_ppg, rec.t_ppg

fig = plt.figure(figsize=(6.3, 4.6), layout="constrained")
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])

# A: around the breath with the largest spike
bp = sosfiltfilt(butter(2, [0.1, 15], btype="band", fs=fp, output="sos"), ir)
br = filters.breathing_band(filters.ppg_lowpass(ir, fp), fp)
pk, _ = find_peaks(br, distance=int(fp))
pk = pk[(tp[pk] > 20) & (tp[pk] < tp[-1] - 20)]
tb = tp[pk[np.argmax([np.max(bp[np.abs(tp - tp[i]) < 0.3]) for i in pk])]]
near = np.abs(tp - tb) < 0.3
tb = tp[near][np.argmax(bp[near])]
win = (tp >= tb - 2.5) & (tp < tb + 3.5)
ax = fig.add_subplot(gs[0, :])
ax.plot(tp[win] - (tb - 2.5), bp[win], color=BLUE, linewidth=0.7)
ax.axvspan(2.3, 2.7, color=ORANGE, alpha=0.15, linewidth=0)
ax.text(2.5, bp[win].max(), "breath", ha="center", va="bottom", fontsize=7, color=INK_2)
calm = win & (tp > tb + 1.3) & (tp < tb + 2.1)
top = bp[calm].max() + 0.15 * np.ptp(bp[win])
ax.annotate("", (3.8, top), (4.6, top), arrowprops=dict(arrowstyle="|-|", color=INK_2, lw=0.7, mutation_scale=2))
ax.text(4.2, top, "heartbeats", ha="center", va="bottom", fontsize=7, color=INK_2)
ax.set_xlim(0, 6)
ax.set_ylim(None, bp[win].max() + 0.3 * np.ptp(bp[win]))
ax.set_title("A  Light filtered from 0.1 to 15 Hz")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Light change (nA)")

# B: spectrum of 60 s of the raw light
seg = (tp >= 100) & (tp < 160)
f = np.fft.rfftfreq(seg.sum(), 1 / fp)
amp = 2 * np.abs(np.fft.rfft(ir[seg] - np.mean(ir[seg]))) / seg.sum()
show = (f >= 0.1) & (f <= 30)
low = show & (f < 1.5)
fb, bmax = f[low][np.argmax(amp[low])], amp[low].max()
band = (f >= 5) & (f <= 7.5)
fh, hmax = f[band][np.argmax(amp[band])], amp[band].max()
ax = fig.add_subplot(gs[1, 0])
ax.loglog(f[show], amp[show], color=BLUE, linewidth=0.6)
ax.text(fb, bmax * 1.3, "breathing\n%.2f Hz" % fb, ha="center", va="bottom", fontsize=7, color=INK_2)
ax.text(fh, hmax * 1.3, "heart\n%.2f Hz" % fh, ha="center", va="bottom", fontsize=7, color=INK_2)
for m in (2, 3):
    nk = show & (np.abs(f - m * fh) < 0.4)
    ax.text(f[nk][np.argmax(amp[nk])], amp[nk].max() * 1.3, "%d×" % m, ha="center", va="bottom", fontsize=7, color=INK_2)
ax.set_ylim(None, hmax * 6)
ax.set_xlim(0.1, 30)
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
ax.minorticks_off()
ax.set_title("B  Spectrum of the raw light")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (nA)")

# C: light averaged on the R waves
lp = filters.ppg_lowpass(ir, fp)
lp = lp - uniform_filter1d(lp, int(fp))
lags = np.arange(-150, 151, 2) / 1000
rt = t[r][(t[r] > tp[0] + 0.2) & (t[r] < tp[-1] - 0.2)]
pulse = np.median([np.interp(x + lags, tp, lp) for x in rt], axis=0)
pulse -= pulse.min()
ax = fig.add_subplot(gs[1, 1])
ax.plot(lags * 1000, pulse, color=BLUE, linewidth=1)
ax.axvline(0, color=AXIS, linewidth=0.6, linestyle=":")
ax.set_title("C  Averaged on the R waves")
ax.set_xlabel("Time from R (ms)")
ax.set_ylabel("Light change (nA)")
plotting.save(fig, "ppg_heart_breath", "thesis")
print("breathing %.2f Hz, heart %.2f Hz, pulse %.1f nA (%.2f %% of the light) over %d R waves" % (
    fb, fh, np.ptp(pulse), 100 * np.ptp(pulse) / np.mean(ir), len(rt)))
