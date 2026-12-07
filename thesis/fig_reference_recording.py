"""Thesis figure: the reference recording (mpcb.recording.FILE) as two panels: 2 s of the ECG and the averaged
beat, with the traces smoothed by a Gaussian filter for display. Heart rate and SDNN are printed, not plotted.

    py -3.13 thesis/fig_reference_recording.py      saves outputs/thesis/reference_recording.png

ECG: mains notches at 50 Hz and its harmonics, then the repo's 3 Hz high-pass (filters.ecg_highpass), which
removes the slow baseline movement with breathing without changing the QRS height.
Display smoothing: Gaussian, sigma = SIGMA_MS, applied forwards (zero phase by construction), then the
trace drawn through a cubic spline. Every number printed is measured on the UNSMOOTHED signal.
Beats free of artefacts: QRS height within 25 % of the median and the beat correlating at least 0.9
with the averaged beat. R times between samples (analysis.r_times), so intervals are not 1.95 ms steps.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb import plotting as panels  # noqa: E402
from mpcb.recording import FILE, output  # noqa: E402

SIGMA_MS = 0.5
SHOW_S = (600.0, 602.0)       # the 2 s of the ECG shown
BEAT_MS = (-100, 40)          # drawn; wide enough for the P wave (PQ about 68 ms here)
PICK_MS = (-40, 40)           # where a beat must match the average to count as free of artefacts
WINDOW_S = 5

settings = dict(p.split("=") for p in open(FILE).readline().split() if "=" in p)
data = pd.read_csv(FILE, comment="#", low_memory=False)
ecg = data[data["ecg_uv"].notna()]
fs = float(settings["ecg_rate"].rstrip("sp"))
t, raw = ecg["time_s"].to_numpy(), ecg["ecg_uv"].to_numpy()
rec = {"ecg": raw}
print("settings:", " ".join("%s=%s" % kv for kv in settings.items() if kv[0] in ("state", "ecg_gain")))
x = filters.notches(rec["ecg"], fs, filters.MAINS_HZ)
x = filters.ecg_highpass(x, fs)
f, p = welch(rec["ecg"], fs=fs, nperseg=int(8 * fs))
near = (f > 45) & (f < 55)
print("mains peak at %.2f Hz (50.56 Hz would mean hidden sample loss)" % f[near][np.argmax(p[near])])

r = analysis.r_waves(rec["ecg"], fs)
rt = analysis.r_times(rec["ecg"], t, fs, r)
ok = ~np.isnan(rt)
r, rt = r[ok], rt[ok]

# beats on a fine grid, read between samples
lag = np.arange(BEAT_MS[0], BEAT_MS[1] + 0.25, 0.25)
xb = filters.ecg_highpass(filters.mains_fitted_out(rec["ecg"], fs), fs)   # beat shape: mains fitted out, as for the intervals
read = CubicSpline(t, xb)
room = (rt + lag[0] / 1000 > t[0]) & (rt + lag[-1] / 1000 < t[-1])
beats = read(rt[room, None] + lag / 1000)
qrs = (lag >= -15) & (lag <= 25)
height = np.ptp(beats[:, qrs], axis=1)
template = np.median(beats, axis=0)
pick = (lag >= PICK_MS[0]) & (lag <= PICK_MS[1])
corr = np.array([np.corrcoef(b[pick], template[pick])[0, 1] for b in beats])
clean = (np.abs(height / np.median(height) - 1) <= 0.25) & (corr >= 0.9)
mean, sd = beats[clean].mean(axis=0), beats[clean].std(axis=0)
rr = np.diff(rt) * 1000
rr = rr[(rr > 0.6 * np.median(rr)) & (rr < 1.4 * np.median(rr))]
mid, hr = [], []
for start in np.arange(t[0], t[-1] - WINDOW_S, WINDOW_S):
    b = rt[(rt >= start) & (rt < start + WINDOW_S)]
    if len(b) > 2:
        mid.append(start + WINDOW_S / 2 - t[0])
        hr.append(60 / np.median(np.diff(b)))
hr = np.array(hr)
print("duration %.0f s; beats detected %d; free of artefacts %d" % (t[-1] - t[0], len(rt), clean.sum()))
lo, hi = np.percentile(rr, [2, 98])
print("heart rate (median interval) %.1f /min (one beat every %.1f ms); 96 %% of intervals between %.0f and %.0f ms"
      % (60000 / np.median(rr), np.median(rr), lo, hi))
sd_n, rmssd = analysis.hrv(rr / 1000, fs)
print("SDNN of normal intervals %.1f ms" % sd_n)
print("averaged QRS height %.0f uV; 5 s heart rate %.0f to %.0f /min" % (np.ptp(mean[qrs]), hr.min(), hr.max()))
for s_ms in (0.5, 1.0, 1.5, 2.0, 3.0):
    sm = gaussian_filter1d(mean, s_ms / 0.25)
    print("  Gaussian sigma %.1f ms: averaged QRS height %.0f uV (%.1f %%)"
          % (s_ms, np.ptp(sm[qrs]), 100 * (np.ptp(sm[qrs]) / np.ptp(mean[qrs]) - 1)))

def smooth_samples(y):
    return gaussian_filter1d(y, SIGMA_MS / 1000 * fs)

panels.figure_style()
fig = plt.figure(figsize=(6.3, 2.4), layout="constrained")
grid = fig.add_gridspec(1, 3)
ax = fig.add_subplot(grid[0, :2])
show = (t >= t[0] + SHOW_S[0] - 0.05) & (t < t[0] + SHOW_S[1] + 0.05)
ts = t[show] - t[0] - SHOW_S[0]
fine = np.arange(0, SHOW_S[1] - SHOW_S[0], 0.0005)
ax.plot(fine, CubicSpline(ts, smooth_samples(x)[show])(fine), color=panels.BLUE, linewidth=0.9)
marks = rt[(rt >= t[0] + SHOW_S[0]) & (rt < t[0] + SHOW_S[1])] - t[0] - SHOW_S[0]
top = ax.get_ylim()[1]
ax.plot(marks, np.full(len(marks), top * 1.08), "v", color=panels.AXIS, markersize=3.5, clip_on=False)
ax.set_xlim(0, SHOW_S[1] - SHOW_S[0])
ax.set_xlabel("Time (s)")
ax.set_ylabel("ECG (µV)")
panels.letter(ax, "A")

ax = fig.add_subplot(grid[0, 2])
sm_mean = gaussian_filter1d(mean, SIGMA_MS / 0.25)
sm_sd = gaussian_filter1d(sd, SIGMA_MS / 0.25)
ax.fill_between(lag, sm_mean - sm_sd, sm_mean + sm_sd, color=panels.BLUE, alpha=0.18, linewidth=0)
ax.plot(lag, sm_mean, color=panels.BLUE)
ax.set_xlim(*BEAT_MS)
ax.set_xlabel("Time from R (ms)")
ax.set_ylabel("ECG (µV)")
panels.letter(ax, "B")

fig.savefig(output("thesis", "reference_recording.png"), dpi=300)
print("5 s heart rate first/last: %.0f / %.0f" % (hr[0], hr[-1]))
