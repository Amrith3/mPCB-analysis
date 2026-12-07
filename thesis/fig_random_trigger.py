"""Thesis figure: the ECG averaged on the detected R waves against averages on random times, in the
reference recording (mpcb.recording.FILE). (A) 2 s of the filtered ECG with the beats marked; (B) the raw
signal, 0.5 Hz high-pass, not notched, averaged on the R times (median) and on 200 sets of random times.

    py -3.13 thesis/fig_random_trigger.py      saves outputs/thesis/random_trigger.png and .pdf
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
from scipy.signal import butter, sosfiltfilt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

FS = 512.0

plotting.figure_style()
with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
    r = rec.r_waves()
    rt = rec.r_times(r)
rt = rt[~np.isnan(rt)]
t = rec.t_ecg
x_show = rec.ecg_filtered()
raw = sosfiltfilt(butter(2, 0.5, "highpass", fs=FS, output="sos"), rec.ecg)     # not notched
lag = np.arange(-100, 60.25, 0.25)    # from -100 ms, so the P wave is in view
read = CubicSpline(t, raw)
ok = (rt + lag[0] / 1000 > t[0]) & (rt + lag[-1] / 1000 < t[-1])
on_r = np.median(read(rt[ok, None] + lag / 1000), axis=0)
rng = np.random.default_rng(1)
random = np.array([np.median(read(rng.uniform(t[0] + 0.1, t[-1] - 0.1, ok.sum())[:, None] + lag / 1000), axis=0)
                   for _ in range(200)])
lo, hi = np.percentile(random, [2.5, 97.5], axis=0)
fig = plt.figure(figsize=(6.3, 3.6), layout="constrained")
grid = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])
ax_a = fig.add_subplot(grid[0, 0])
s0 = 300
k = (t >= s0) & (t < s0 + 2)
ax_a.plot(t[k] - s0, x_show[k], color=plotting.BLUE, linewidth=0.7)
m = rt[(rt >= s0) & (rt < s0 + 2)] - s0
top = np.max(x_show[k])
ax_a.plot(m, np.full(len(m), 1.12 * top), "v", color=plotting.AXIS, markersize=3, clip_on=False)
ax_a.set_xlim(0, 2)
ax_a.set_xlabel("Time (s)")
ax_a.set_ylabel("ECG (µV)")
ax_b = fig.add_subplot(grid[0, 1])
ax_b.fill_between(lag, lo, hi, color="0.8", linewidth=0, label="random times")
ax_b.plot(lag, on_r, color=plotting.BLUE, label="on the R waves")
ax_b.set_xlim(-100, 60)
ax_b.set_xlabel("Time from R (ms)")
ax_b.set_ylabel("Averaged signal (µV)")
ax_b.legend(loc="upper right")
for ax, text in zip((ax_a, ax_b), "AB"):
    plotting.letter(ax, text)
plotting.save(fig, "random_trigger", "thesis")
q = (lag >= -15) & (lag <= 25)
print("%d beats; averaged QRS %.0f µV; random averages within %.1f µV of zero (2.5-97.5 %%); beats in the 2 s shown %d"
      % (ok.sum(), np.ptp(on_r[q]), np.max(np.abs([lo, hi])), len(m)))
