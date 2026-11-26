"""ECG and PPG recorded at the same time (mpcb.recording.FILE, 22 Oct 14:54:30, the 30 g mouse).

A, B: 3 s of the ECG (3 Hz high-pass, 50 and 150 Hz notches) and of the IR heart band, the R waves
marked on both. C: the IR heart band averaged on the R waves (median, -50 to 150 ms read
every 2 ms, as isoflurane/sessions.dose_averages), against the 2.5-97.5 % range of 200 averages on
random times. D: ECG and PPG heart rate per 30 s piece (as hr_agreement.py).

Blood absorbs the light, so the light falls when the pulse arrives: the PPG is drawn upside down
(blood up). Times are real: the ECG is moved filters.ECG_DELAY_MS earlier, because the chip outputs
each sample that late. Marked in C: the most blood (pulse peak) and the steepest rise (pulse arrival).
"""
import contextlib
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb import plotting as panels  # noqa: E402
from mpcb.recording import Recording  # noqa: E402

SHOW_S = (300, 303)
WINDOW_S = 30
PULSE_MS = (-50, 150)

with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording()
fe, te = rec.fs_ecg, rec.t_ecg
fp, tp = rec.fs_ppg, rec.t_ppg
ecg = rec.ecg_filtered()
light = filters.ppg_lowpass(rec.ir_nA, fp)
heart = filters.heart_band(light, fp)
level = np.mean(light)

r = analysis.r_waves(rec.ecg, fe)
rt = analysis.r_times(rec.ecg, te, fe, r)
rt = rt[~np.isnan(rt)]
lag = np.arange(PULSE_MS[0], PULSE_MS[1], 2)
read = CubicSpline(tp, -100 * heart / level)                 # % of the light level, blood up, at any time
ok = (rt + lag[0] / 1000 > tp[0]) & (rt + lag[-1] / 1000 < tp[-1])
pulse = np.median(read(rt[ok, None] + lag / 1000), axis=0)
rng = np.random.default_rng(1)
random = np.array([np.median(read(rng.uniform(tp[0] + 0.1, tp[-1] - 0.2, ok.sum())[:, None] + lag / 1000), axis=0)
                   for _ in range(200)])
lo, hi = np.percentile(random, [2.5, 97.5], axis=0)
real = lag + filters.ECG_DELAY_MS                            # ms from the real R wave
rr_ms = 1000 * np.median(np.diff(rt))
after = (real >= 0) & (real < rr_ms)
peak_ms = real[after][np.argmax(pulse[after])]
arrival_ms = real[after][np.argmax(np.gradient(pulse, lag)[after])]
print("beats averaged:", ok.sum(), "; after the real R wave: pulse peak (most blood)", peak_ms,
      "ms, arrival (steepest rise)", arrival_ms, "ms;",
      "size", round(np.ptp(pulse), 3), "% of the light level; random range up to",
      round(np.max(np.abs([lo, hi])), 4), "%")

mid, ecg_hr, ppg_hr = [], [], []
for start in np.arange(te[0], te[-1] - WINDOW_S, WINDOW_S):
    beats = rt[(rt >= start) & (rt < start + WINDOW_S)]
    near = (tp >= start) & (tp < start + WINDOW_S)
    if len(beats) < 3:
        continue
    f, p = welch(heart[near], fs=fp, nperseg=int(10 * fp), nfft=int(60 * fp))
    band = (f >= filters.HEART_HZ[0]) & (f <= filters.HEART_HZ[1])
    mid.append(start + WINDOW_S / 2)
    ecg_hr.append(60 / np.median(np.diff(beats)))
    ppg_hr.append(60 * f[band][np.argmax(p[band])])
mid, ecg_hr, ppg_hr = np.array(mid), np.array(ecg_hr), np.array(ppg_hr)
agree = np.abs(ppg_hr / ecg_hr - 1) <= 0.05
print("pieces:", len(mid), "; PPG within 5 % of ECG in", agree.sum(), "; medians ECG",
      round(np.median(ecg_hr), 1), "PPG", round(np.median(ppg_hr), 1),
      "; ECG range", round(ecg_hr.min()), "-", round(ecg_hr.max()))
for t, n in rec.notes:
    print("note at", round(t), "s:", n)

panels.figure_style()
fig = plt.figure(figsize=(6.3, 5.0), layout="constrained")
grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])
show_e = (te >= SHOW_S[0]) & (te < SHOW_S[1])
show_p = (tp >= SHOW_S[0]) & (tp < SHOW_S[1])
marks = rt[(rt >= SHOW_S[0]) & (rt < SHOW_S[1])] - SHOW_S[0] - filters.ECG_DELAY_MS / 1000

ax_a = fig.add_subplot(grid[0, :])
ax_a.plot(te[show_e] - SHOW_S[0] - filters.ECG_DELAY_MS / 1000, ecg[show_e], color=panels.BLUE, linewidth=0.8)
ax_a.set_ylabel("ECG (µV)")
ax_b = fig.add_subplot(grid[1, :], sharex=ax_a)
ax_b.plot(tp[show_p] - SHOW_S[0], -100 * heart[show_p] / level, color=panels.ORANGE, linewidth=0.8)
ax_b.set_ylabel("PPG heart band,\nblood up (% of light)")
ax_b.set_xlabel("Time (s)")
for ax in (ax_a, ax_b):
    for m in marks:
        ax.axvline(m, color=panels.AXIS, linewidth=0.5, linestyle="--", zorder=0)
ax_a.set_xlim(0, SHOW_S[1] - SHOW_S[0])

ax_c = fig.add_subplot(grid[2, 0])
ax_c.fill_between(real, lo, hi, color="0.85", linewidth=0, label="random times")
ax_c.plot(real, pulse, color=panels.ORANGE, label="on the R waves")
ax_c.axvline(0, color=panels.AXIS, linewidth=0.5, zorder=0)
for t_ms, name in ((peak_ms, "peak"), (arrival_ms, "arrival")):
    y = np.interp(t_ms, real, pulse)
    ax_c.plot(t_ms, y, "o", color=panels.INK, markersize=2.5)
    ax_c.annotate("%s %.0f ms" % (name, t_ms), (t_ms, y), xytext=(4, 2 if name == "peak" else -8),
                  textcoords="offset points", fontsize=6.5, color=panels.INK_2)
ax_c.set_xlabel("Time from the real R wave (ms)")
ax_c.set_ylabel("Averaged pulse,\nblood up (% of light)")
ax_c.legend(loc="lower left")

ax_d = fig.add_subplot(grid[2, 1])
ax_d.plot(mid / 60, ecg_hr, "-", color=panels.BLUE, label="ECG")
ax_d.plot(mid / 60, ppg_hr, "o", color=panels.ORANGE, label="PPG")
ax_d.set_xlabel("Time (min)")
ax_d.set_ylabel("Heart rate (beats/min)")
ax_d.legend(loc="best")

for ax, text in zip((ax_a, ax_b, ax_c, ax_d), "ABCD"):
    panels.letter(ax, text)
fig.align_ylabels([ax_a, ax_b, ax_c])
panels.save(fig, "simultaneous")
