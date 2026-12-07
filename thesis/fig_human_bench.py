"""Thesis figure: the bench recording on human skin (data/human_bench.zip, 9 Jul): (A) 6 s of the ECG,
notches at 50 Hz and its harmonics, 0.5 Hz high-pass, smoothed for display with a Gaussian (sigma
HUMAN_SIGMA_MS) through a cubic spline; (B) the infrared heart band (0.7-3 Hz) upside down; (C) the
averaged beat, smoothed the same way; (D) ECG and optical heart rate; (E) skin temperature of the finger.
Values are printed unsmoothed.

    py -3.13 thesis/fig_human_bench.py      saves outputs/thesis/human_bench.png and .pdf
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.signal import butter, sosfiltfilt, welch  # noqa: E402

MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MAIN)
sys.path.insert(0, os.path.join(MAIN, "scripts"))
from bench_recordings import FOLDER, FS, averaged, human_beats, load  # noqa: E402
from mpcb import filters, plotting  # noqa: E402
from mpcb.recording import unzip  # noqa: E402

FINGER_OFF_S = 123.0     # panel E ends here: afterwards the sensor is off the skin
HUMAN_SIGMA_MS = 6.0     # cosmetic display smoothing, -3 dB near 22 Hz; keeps 77 % of the averaged QRS height

plotting.figure_style()
unzip("human_bench")
PATH = os.path.join(FOLDER, "h_0709_123253.csv")
rec = load(PATH)
t, tp, fsp = rec["t"], rec["tp"], rec["fsp"]
r, pieces, hp = human_beats(rec["ecg"], t)
rt = t[r]
light = filters.ppg_lowpass(rec["ir"], fsp)
heart = sosfiltfilt(butter(2, [0.7, 3.0], "bandpass", fs=fsp, output="sos"), light)
start, length = t[0] + 60, 6
fig = plt.figure(figsize=(6.3, 4.6), layout="constrained")
grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.2])
ax_a = fig.add_subplot(grid[0, :])
k = (t >= start) & (t < start + length)
hp_smooth = gaussian_filter1d(hp, HUMAN_SIGMA_MS / 1000 * FS)
fine = np.arange(0, length, 0.0005)
kk = (t >= start - 0.05) & (t < start + length + 0.05)
ax_a.plot(fine, CubicSpline(t[kk] - start, hp_smooth[kk])(fine), color=plotting.BLUE, linewidth=0.8)
marks = rt[(rt >= start) & (rt < start + length)] - start
ax_a.set_ylabel("ECG (µV)")
ax_b = fig.add_subplot(grid[1, :], sharex=ax_a)
kp = (tp >= start) & (tp < start + length)
ax_b.plot(tp[kp] - start, -100 * heart[kp] / np.mean(light), color=plotting.ORANGE, linewidth=0.9)
ax_b.set_ylabel("Infrared (%)")
ax_b.set_xlabel("Time (s)")
for ax in (ax_a, ax_b):
    for m in marks:
        ax.axvline(m, color=plotting.AXIS, linewidth=0.5, linestyle="--", zorder=0)
ax_a.set_xlim(0, length)
ax_c = fig.add_subplot(grid[2, 0])
lag, beats = averaged(hp, t, rt, (-300, 500))
qrs = (lag >= -60) & (lag <= 60)
height = np.ptp(beats[:, qrs], axis=1)
template = np.median(beats, axis=0)
corr = np.array([np.corrcoef(b, template)[0, 1] for b in beats])
clean = (np.abs(height / np.median(height) - 1) <= 0.25) & (corr >= 0.9)     # as ecg_example.py
mean, sd = np.mean(beats[clean], axis=0), np.std(beats[clean], axis=0)
lag_f = np.arange(lag[0], lag[-1], 0.25)                     # drawn at 4000 per second, then the same Gaussian
step = HUMAN_SIGMA_MS / 0.25
mean_s = gaussian_filter1d(CubicSpline(lag, mean)(lag_f), step)
sd_s = gaussian_filter1d(CubicSpline(lag, sd)(lag_f), step)
ax_c.fill_between(lag_f, mean_s - sd_s, mean_s + sd_s, color=plotting.BLUE, alpha=0.18, linewidth=0)
ax_c.plot(lag_f, mean_s, color=plotting.BLUE)
print("display smoothing keeps %.0f %% of the averaged QRS height" % (100 * np.ptp(mean_s[(lag_f >= -60) & (lag_f <= 60)]) / np.ptp(mean[qrs])))
ax_c.set_xlim(-300, 500)
ax_c.set_xlabel("Time from R (ms)")
ax_c.set_ylabel("ECG (µV)")
ax_d = fig.add_subplot(grid[2, 1])
mid, hr = [], []
rr_all, rr_t = np.diff(rt), rt[1:]
for s0 in np.arange(t[0], t[-1] - 5, 5):
    rr = rr_all[(rr_t >= s0) & (rr_t < s0 + 5) & (rr_all > 0.3) & (rr_all < 1.5)]
    if len(rr) >= 3:                      # as analysis.window_heart_rate: no interval 30 % off the median
        mid.append(s0 + 2.5 - t[0])
        hr.append(60 / np.mean(rr[np.abs(rr / np.median(rr) - 1) < 0.3]))
omid, ohr, oreg = [], [], []
for s0 in np.arange(tp[0], tp[-1] - 30 + 1e-6, 30):
    kk = (tp >= s0) & (tp < s0 + 30)
    f, p = welch(heart[kk], fs=fsp, nperseg=int(10 * fsp), nfft=int(60 * fsp))
    band = (f >= 0.7) & (f <= 3.0)
    omid.append(s0 + 15 - t[0])
    ohr.append(60 * f[band][np.argmax(p[band])])
    y = heart[kk] - np.mean(heart[kk])
    alike = np.correlate(y, y, mode="full")[len(y) - 1:] / (len(y) - np.arange(len(y)))
    oreg.append((alike[int(fsp / 3):int(1.5 * fsp)] / alike[0]).max() >= 0.5)
ax_d.plot(mid, hr, color=plotting.BLUE, label="ECG, 5 s")
omid, ohr, oreg = map(np.array, (omid, ohr, oreg))
ax_d.plot(omid[oreg], ohr[oreg], "o", color=plotting.ORANGE, label="optical, 30 s")
ax_d.plot(omid[~oreg], ohr[~oreg], "o", color=plotting.ORANGE, markerfacecolor="white", label="optical, not regular")
ax_d.set_ylim(40, 100)
ax_d.set_xlabel("Time (s)")
ax_d.set_ylabel("Heart rate (beats/min)")
ax_d.legend(loc="upper right")
ax_e = fig.add_subplot(grid[2, 2])
raw = pd.read_csv(PATH, comment="#", usecols=["time_s", "temp_c"], low_memory=False).dropna()
tt, temp = raw["time_s"].to_numpy(), raw["temp_c"].to_numpy()
on_skin = tt - t[0] < FINGER_OFF_S          # the finger was lifted off the sensor at 123.5 s (infrared fell to a fifth)
tt, temp = tt[on_skin], temp[on_skin]
ax_e.plot(tt - t[0], temp, color=plotting.BLUE, linewidth=1.0)
ax_e.set_xlabel("Time (s)")
ax_e.set_ylabel("Skin temperature (°C)")
print("finger temperature %.2f to %.2f °C, first %.2f, last %.2f, over %.0f s"
      % (temp.min(), temp.max(), temp[0], temp[-1], tt[-1] - tt[0]))
for ax, text in zip((ax_a, ax_b, ax_c, ax_d, ax_e), "ABCDE"):
    plotting.letter(ax, text)
fig.align_ylabels([ax_a, ax_b, ax_c])
plotting.save(fig, "human_bench", "thesis")
print("%d beats, %d free of artefacts averaged; ECG 5 s rate %.1f-%.1f; optical %s regular %s"
      % (len(beats), clean.sum(), min(hr), max(hr), [round(v, 1) for v in ohr], list(oreg)))
