"""Figures of the thesis that are not in the results report, saved in outputs/early/:

human_bench.png        human bench recording, ECG and optical pulse
electrodes.png         1.5 s of the ECG for each electrode type and placement
temperature.png        skin temperature per recording, human finger and isoflurane sessions
breathing_harmonics.png breathing harmonics in the optical spectrum of a recording without a beat
random_trigger.png     ECG averaged on the R waves against averages on random times

ECG traces are notched at 50 Hz and its harmonics and high-passed at 3 Hz (as early_recordings.py);
for display they are smoothed with a Gaussian filter (sigma 0.5 ms) and drawn through a cubic spline.
Every value printed is measured on the unsmoothed signal.

    python early/thesis_figures.py DATA_FOLDER      (the folder with the development recordings)
"""
import contextlib
import glob
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_recordings import FS, MURINE, averaged, human_beats, load  # noqa: E402
from mpcb import analysis, filters, plotting  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402
from mpcb.sessions import SESSIONS, files  # noqa: E402

DATA = sys.argv[1]
SIGMA_MS = 0.5
HUMAN_SIGMA_MS = 4.0     # human bench display smoothing; the human QRS is ~10x wider than the mouse's
SESSION_ID = {"8 Oct": "S17", "20 Oct": "S18", "22 Oct, 30 g": "S19", "22 Oct, 25 g": "S20", "26 Oct, 30 g": "S21"}


def ecg_clean(ecg):
    return filters.ecg_highpass(filters.notches(ecg, FS, filters.MAINS_HZ), FS)


def smooth_trace(ax, t, x, start, length, **kw):
    """Draw length s of x from start, smoothed (Gaussian, SIGMA_MS) and through a cubic spline."""
    k = (t >= start - 0.05) & (t < start + length + 0.05)
    y = gaussian_filter1d(x, SIGMA_MS / 1000 * FS)[k]
    fine = np.arange(0, length, 0.0005)
    ax.plot(fine, CubicSpline(t[k] - start, y)(fine), linewidth=0.8, **kw)
    ax.set_xlim(0, length)


plotting.figure_style()

# ---------------------------------------------------------------- human bench recording
rec = load(os.path.join(DATA, "h_0709_123253.csv"))
t, tp, fsp = rec["t"], rec["tp"], rec["fsp"]
r, pieces, hp = human_beats(rec["ecg"], t)
rt = t[r]
light = filters.ppg_lowpass(rec["ir"], fsp)
heart = sosfiltfilt(butter(2, [0.7, 3.0], "bandpass", fs=fsp, output="sos"), light)
start, length = t[0] + 60, 6
fig = plt.figure(figsize=(6.3, 4.6), layout="constrained")
grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2])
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
print("Human bench: display smoothing keeps %.0f %% of the averaged QRS height" % (100 * np.ptp(mean_s[(lag_f >= -60) & (lag_f <= 60)]) / np.ptp(mean[qrs])))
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
ax_d.legend(loc="lower right")
for ax, text in zip((ax_a, ax_b, ax_c, ax_d), "ABCD"):
    plotting.letter(ax, text)
fig.align_ylabels([ax_a, ax_b, ax_c])
plotting.save(fig, "human_bench", "early")
print("Human bench: %d beats, %d free of artefacts averaged; ECG 5 s rate %.1f-%.1f; optical %s regular %s"
      % (len(beats), clean.sum(), min(hr), max(hr), [round(v, 1) for v in ohr], list(oreg)))

# ---------------------------------------------------------------- electrode types and placements
order = ["m_0709_162855.csv", "m_0820_150938.csv", "m_0918_100836.csv",
         "m_0819_154122.csv", "m_0827_134007.csv", "m_0918_101859.csv"]
fig, axs = plt.subplots(2, 3, figsize=(6.3, 3.6), layout="constrained")
for i, name in enumerate(order):
    ax = axs[i // 3, i % 3]
    rec = load(os.path.join(DATA, name))
    x = ecg_clean(rec["ecg"])
    n = int(1.5 * FS)
    starts = np.arange(int(2 * FS), len(x) - n - int(2 * FS), n)          # a typical stretch: the 1.5 s
    size = np.array([np.ptp(x[k:k + n]) for k in starts])                  # with the median peak to peak
    k0 = starts[np.argsort(size)[len(size) // 2]]
    smooth_trace(ax, rec["t"], x, rec["t"][k0], 1.5, color=plotting.BLUE)
    placement, electrodes = MURINE[name]
    ax.set_title(electrodes, loc="left", color=plotting.INK_2)
    if i < 3:
        ax.annotate(placement[0].upper() + placement[1:], xy=(0.5, 1.22), xycoords="axes fraction", ha="center",
                    fontweight="bold", fontsize=8)
    if i % 3 == 0:
        ax.set_ylabel("ECG (µV)")
    if i >= 3:
        ax.set_xlabel("Time (s)")
    plotting.letter(ax, "ABCDEF"[i])
plotting.save(fig, "electrodes", "early")
print("Electrodes saved")

# ---------------------------------------------------------------- skin temperature per recording
groups, labels = [], []
human = []
for f in sorted(glob.glob(os.path.join(DATA, "h_*.csv"))):
    rec = load(f)
    light = filters.ppg_lowpass(rec["ir"], rec["fsp"])
    heart = sosfiltfilt(butter(2, [0.7, 3.0], "bandpass", fs=rec["fsp"], output="sos"), light)
    regular = []
    for s0 in np.arange(rec["tp"][0], rec["tp"][-1] - 30 + 1e-6, 30):
        kk = (rec["tp"] >= s0) & (rec["tp"] < s0 + 30)
        y = heart[kk] - np.mean(heart[kk])
        alike = np.correlate(y, y, mode="full")[len(y) - 1:] / (len(y) - np.arange(len(y)))
        part = alike[int(rec["fsp"] / 3):int(1.5 * rec["fsp"])] / alike[0]
        regular.append(part.max() >= 0.5)
    human.append((np.mean(rec["temp"]), np.min(rec["temp"]), np.max(rec["temp"]), np.mean(regular) >= 0.5))
mice = {}
for name in SESSIONS:
    vals = []
    for f in files(name):
        with contextlib.redirect_stdout(io.StringIO()):
            rr = Recording(f)
        tc = rr.temp_c[~np.isnan(rr.temp_c)]
        vals.append((np.mean(tc), np.min(tc), np.max(tc)))
    mice[SESSION_ID[name]] = vals
fig, ax = plt.subplots(figsize=(6.3, 2.8), layout="constrained")
cats = ["Finger"] + sorted(mice)
for j, (m, lo, hi, on) in enumerate(human):
    xj = 0 + (j - 2.5) * 0.07
    ax.plot([xj, xj], [lo, hi], color=plotting.ORANGE, linewidth=0.8, alpha=0.6)
    ax.plot(xj, m, "o", color=plotting.ORANGE, markersize=4, markerfacecolor=plotting.ORANGE if on else "white")
for i, sid in enumerate(sorted(mice), start=1):
    vals = mice[sid]
    for j, (m, lo, hi) in enumerate(vals):
        xj = i + (j - (len(vals) - 1) / 2) * 0.07
        ax.plot([xj, xj], [lo, hi], color=plotting.BLUE, linewidth=0.8, alpha=0.6)
        ax.plot(xj, m, "o", color=plotting.BLUE, markersize=4)
ax.set_xticks(range(len(cats)), cats)
ax.set_xlim(-0.6, len(cats) - 0.4)
ax.set_ylabel("Skin temperature (°C)")
ax.plot([], [], "o", color=plotting.ORANGE, label="finger, optical pulse")
ax.plot([], [], "o", color=plotting.ORANGE, markerfacecolor="white", label="finger, no optical pulse")
ax.plot([], [], "o", color=plotting.BLUE, label="mouse under isoflurane")
ax.legend(loc="upper right")
plotting.save(fig, "temperature", "early")
allm = [v for vs in mice.values() for v in vs]
print("Temperature: finger means %s; mouse recording means %.1f-%.1f, single readings %.1f-%.1f"
      % ([(round(m, 1), on) for m, _, _, on in human], min(v[0] for v in allm), max(v[0] for v in allm),
         min(v[1] for v in allm), max(v[2] for v in allm)))

# ---------------------------------------------------------------- breathing harmonics, no beat
rec = load(os.path.join(DATA, "m_0709_162855.csv"))
t, tp, fsp = rec["t"], rec["tp"], rec["fsp"]
band20 = sosfiltfilt(butter(2, [20, 90], "bandpass", fs=FS, output="sos"), filters.notches(rec["ecg"], FS, filters.MAINS_HZ))
light = filters.ppg_lowpass(rec["ir"], fsp)
breath = filters.breathing_band(light, fsp)
n = int(30 * fsp)
rates = [analysis.breathing_rate(breath[i:i + n], fsp) for i in range(0, len(breath) - n + 1, n)]
f0 = np.nanmedian(rates)
fig = plt.figure(figsize=(6.3, 4.8), layout="constrained")
grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25])
s0 = t[0] + 100
ax_a = fig.add_subplot(grid[0, 0])
k = (t >= s0) & (t < s0 + 0.2)
ax_a.plot(1000 * (t[k] - s0), rec["ecg"][k] / 1000, color=plotting.BLUE, linewidth=0.8)
ax_a.set_xlabel("Time (ms)")
ax_a.set_ylabel("Raw ECG (mV)")
ax_b = fig.add_subplot(grid[0, 1])
k = (t >= s0) & (t < s0 + 2)
ax_b.plot(t[k] - s0, band20[k] / 1000, color=plotting.BLUE, linewidth=0.6)
ax_b.set_xlim(0, 2)
ax_b.set_xlabel("Time (s)")
ax_b.set_ylabel("20–90 Hz (mV)")
ax_c = fig.add_subplot(grid[1, :])
kp = (tp >= s0) & (tp < s0 + 10)
ax_c.plot(tp[kp] - s0, light[kp] - np.mean(light[kp]), color=plotting.ORANGE, linewidth=0.8)
ax_c.plot(tp[kp] - s0, np.zeros(kp.sum()), alpha=0)
ax_c.set_xlim(0, 10)
ax_c.set_xlabel("Time (s)")
ax_c.set_ylabel("IR (counts)")
ax_d = fig.add_subplot(grid[2, :])
f, p = welch(light - np.mean(light), fs=fsp, nperseg=int(20 * fsp), nfft=int(120 * fsp))
kf = (f * 60 >= 20) & (f * 60 <= 700)
ax_d.semilogy(60 * f[kf], p[kf], color=plotting.ORANGE, linewidth=0.8)
for h in range(1, int(700 // f0) + 1):
    ax_d.axvline(h * f0, color=plotting.AXIS, linewidth=0.5, linestyle="--", zorder=0)
ax_d.axvspan(200, 500, color="0.93", zorder=-1, linewidth=0)
ax_d.set_xlim(20, 700)
ax_d.set_xlabel("Frequency (per minute)")
ax_d.set_ylabel("IR power (a.u.)")
ax_d.grid(False)
for ax, text in zip((ax_a, ax_b, ax_c, ax_d), "ABCD"):
    plotting.letter(ax, text)
plotting.save(fig, "breathing_harmonics", "early")
inside = kf & (60 * f >= 200) & (60 * f <= 500)
peak = 60 * f[inside][np.argmax(p[inside])]
print("Breathing harmonics: breathing %.1f /min (%d of %d pieces); strongest optical peak at 200-500 /min: %.1f /min = %.2f x breathing"
      % (f0, np.sum(~np.isnan(rates)), len(rates), peak, peak / f0))

# ---------------------------------------------------------------- averaged on R against random times
with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
    r = rec.r_waves()
    rt = rec.r_times(r)
rt = rt[~np.isnan(rt)]
t = rec.t_ecg
x_show = rec.ecg_filtered()
raw = sosfiltfilt(butter(2, 0.5, "highpass", fs=FS, output="sos"), rec.ecg)     # not notched
lag = np.arange(-60, 60.25, 0.25)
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
ax_b.set_xlim(-60, 60)
ax_b.set_xlabel("Time from R (ms)")
ax_b.set_ylabel("Averaged signal (µV)")
ax_b.legend(loc="upper right")
for ax, text in zip((ax_a, ax_b), "AB"):
    plotting.letter(ax, text)
plotting.save(fig, "random_trigger", "early")
q = (lag >= -15) & (lag <= 25)
print("Random trigger: %d beats; averaged QRS %.0f µV; random averages within %.1f µV of zero (2.5-97.5 %%); beats in the 2 s shown %d"
      % (ok.sum(), np.ptp(on_r[q]), np.max(np.abs([lo, hi])), len(m)))
