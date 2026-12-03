"""Thesis figures for the theoretical background, from simulated signals only (no recording):
  ppg_harmonics   (A) a simulated optical signal: a sharply peaked breathing wave plus a small pulse;
                  (B) its spectrum, where breathing harmonics fall into the cardiac band.
  filter_basics   (A) Butterworth low-pass gain for orders 1, 2 and 4 (Eq. 2.3); (B) a 50 Hz notch, Q = 30,
                  at 512 samples/s; (C) its ringing after a QRS-like pulse.
  beat_averaging  (A) a simulated beat in noise, single and averaged over 10, 100 and 1000 beats;
                  (B) the SNR gain against N, with 10 log10 N (Eq. 2.5).

    py -3.13 thesis/fig_background.py      saves outputs/thesis/<name>.png and .pdf, prints the checks
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import iirnotch, lfilter, freqz, welch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting  # noqa: E402
from mpcb.plotting import BLUE, INK, INK_2, ORANGE  # noqa: E402

plotting.figure_style()
rng = np.random.default_rng(1)
W = 6.3   # inches, full text width

# ---- optical signal: breathing at 75 per minute, pulse at 420 per minute -------------------------------
fs, T = 200.0, 60.0
t = np.arange(0, T, 1 / fs)
fb, fh = 75 / 60, 420 / 60
phase = (t * fb) % 1
breath = np.exp(-((phase - 0.5) / 0.035) ** 2)                # a short, sharp breath once per cycle
pulse = 0.5 * (1 + np.sin(2 * np.pi * fh * t))
ac = 0.6 * breath + 0.08 * pulse + 0.01 * rng.standard_normal(t.size)   # in % of the static light
f, p = welch(ac, fs, nperseg=int(20 * fs), nfft=int(120 * fs))
bpm = f * 60
fig, ax = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"width_ratios": [1, 1.3]})
k = t < 3
ax[0].plot(t[k], ac[k], color=INK, lw=0.9)
ax[0].set(xlabel="Time (s)", ylabel="Pulsatile part (% of static light)")
band = (bpm >= 300) & (bpm <= 600)
ax[1].axvspan(300, 600, color="#efeee8", lw=0)
ax[1].semilogy(bpm[bpm <= 900], p[bpm <= 900], color=INK, lw=0.9)
pk = lambda x: p[np.argmin(abs(bpm - x))]                  # noqa: E731
ax[1].plot([420], [pk(420) * 2.5], "v", color=ORANGE, ms=4)
ax[1].text(420, 3e-5, "heart, 420", ha="center", color=ORANGE, fontsize=7,
           bbox=dict(boxstyle="square,pad=0.15", fc="#efeee8", ec="none"))
ax[1].annotate("breathing, 75", (75, pk(75)), xytext=(6, 2), textcoords="offset points", color=BLUE, fontsize=7)
ax[1].text(450, 1.5e-8, "cardiac band", ha="center", va="bottom", color=INK_2, fontsize=7)
ax[1].set(xlabel="Frequency (min$^{-1}$)", ylabel="Power (a.u.)", xlim=(0, 900), ylim=(1e-8, None))
ax[1].grid(False)
plotting.letter(ax[0], "A"); plotting.letter(ax[1], "B")
fig.tight_layout(); plotting.save(fig, "ppg_harmonics", "thesis"); plt.close(fig)
stronger = [h * 75 for h in range(4, 9) if pk(h * 75) > pk(420)]
print("breathing harmonics in 300-600 per minute stronger than the heart line:", stronger)

# ---- filters ------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(W, 2.1))
x = np.logspace(-1, 1, 400)
for n, c in ((1, INK_2), (2, BLUE), (4, ORANGE)):
    g = -10 * np.log10(1 + x ** (2 * n))
    ax[0].semilogx(x, g, color=c, label=f"n = {n}")
    print(f"Butterworth n={n}: {g[np.argmin(abs(x - 1))]:.2f} dB at fc, {g[-1] - g[np.argmin(abs(x - 1))]:.1f} dB per decade")
ax[0].axhline(-3, color=INK_2, lw=0.5, ls=":")
ax[0].set(xlabel="f / f$_c$", ylabel="Gain (dB)", ylim=(-90, 5))
ax[0].legend(loc="lower left")
FS = 512.0
b, a = iirnotch(50, 30, FS)
w, h = freqz(b, a, worN=np.linspace(40, 60, 2001), fs=FS)
gdb = 20 * np.log10(abs(h))
ax[1].plot(w, gdb, color=INK)
ax[1].set(xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(-40, 3))
edge = w[gdb <= -3]
print(f"notch 50 Hz Q=30: 3 dB width {edge[-1] - edge[0]:.2f} Hz")
tt = np.arange(-0.05, 0.4, 1 / FS)
qrs = np.exp(-0.5 * (tt / 0.002) ** 2)                     # a pulse of about 10 ms
y = lfilter(b, a, qrs)
ax[2].plot(tt * 1000, qrs, color=INK_2, lw=0.8, label="input")
ax[2].plot(tt * 1000, y, color=ORANGE, lw=0.8, label="after the notch")
ax[2].set(xlabel="Time (ms)", ylabel="Amplitude (a.u.)")
ax[2].legend(loc="upper right")
tau = 1 / (np.pi * 50 / 30)
ring = abs(y - qrs)
late = ring[(tt > tau) & (tt < tau + 0.02)].max() / ring[(tt > 0.01) & (tt < 0.03)].max()
print(f"notch ringing: time constant {tau * 1000:.0f} ms, envelope after one time constant {late:.2f} (1/e = 0.37)")
for i, L in enumerate("ABC"):
    plotting.letter(ax[i], L)
fig.tight_layout(); plotting.save(fig, "filter_basics", "thesis"); plt.close(fig)

# ---- averaging ----------------------------------------------------------------------------------------
tb = np.arange(-0.04, 0.06, 1 / FS)
beat = (np.exp(-0.5 * ((tb + 0.03) / 0.004) ** 2) * 0.1 + np.exp(-0.5 * (tb / 0.0025) ** 2)
        - 0.25 * np.exp(-0.5 * ((tb - 0.008) / 0.003) ** 2))
noise_sd = 1.0
beats = beat + noise_sd * rng.standard_normal((1000, tb.size))
snr = lambda avg: 10 * np.log10(np.mean(beat ** 2) / np.mean((avg - beat) ** 2))   # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
for i, n in enumerate((1, 10, 100, 1000)):
    ax[0].plot(tb * 1000, beats[:n].mean(0) - 2.2 * i, color=INK if n < 1000 else ORANGE, lw=0.8)
    ax[0].text(62, -2.2 * i, f"N = {n}", va="center", fontsize=7, color=INK_2)
ax[0].set(xlabel="Time from R (ms)", yticks=[], xlim=(-40, 75))
ax[0].grid(False); ax[0].spines["left"].set_visible(False)
N = np.unique(np.logspace(0, 3, 25).astype(int))
gain = [snr(beats[:n].mean(0)) - snr(beats[0]) for n in N]
ax[1].semilogx(N, 10 * np.log10(N), color=INK_2, lw=0.8, label="10 log$_{10}$ N")
ax[1].semilogx(N, gain, "o", color=ORANGE, ms=3, label="simulated")
ax[1].set(xlabel="Number of beats N", ylabel="SNR gain (dB)")
ax[1].legend(loc="upper left")
plotting.letter(ax[0], "A"); plotting.letter(ax[1], "B")
fig.tight_layout(); plotting.save(fig, "beat_averaging", "thesis"); plt.close(fig)
print(f"averaging: single-beat SNR {snr(beats[0]):.1f} dB, gain at N=1000 {gain[-1]:.1f} dB (theory 30.0)")
