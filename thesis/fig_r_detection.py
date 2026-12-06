"""Thesis figure: the steps of the R-wave detector (analysis.r_waves and beats_in) on one 30 s piece of the
reference recording (mpcb.recording.FILE): (A) autocorrelation of the band energy and the beat interval
taken from it, (B) the 20-90 Hz band with the height threshold and the peaks taken, (C) the filtered ECG
with each mark moved to the R peak.

    py -3.13 thesis/fig_r_detection.py      saves outputs/thesis/r_detection.png and .pdf
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, correlate, find_peaks, sosfiltfilt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, plotting  # noqa: E402
from mpcb.recording import load  # noqa: E402

SHOW_S = 600.0          # start of the 1 s shown, as in Figure 5.2
LENGTH_S = 1.0

plotting.figure_style()
rec = load()
fs, t = rec.fs_ecg, rec.t_ecg
pieces = []
r_final = rec.r_waves(pieces)
first, last, _ = next(p for p in pieces if t[p[0]] <= SHOW_S < t[p[1] - 1])

# the same steps as analysis.r_waves / beats_in, kept for drawing
x = filters.notches(rec.ecg, fs, filters.MAINS_HZ)
band = sosfiltfilt(butter(2, [20, 90], "bandpass", fs=fs, output="sos"), x)[first:last]
energy = band ** 2
energy = np.minimum(energy, np.percentile(energy, 99))
energy = sosfiltfilt(butter(2, 15, "lowpass", fs=fs, output="sos"), energy)
energy -= np.mean(energy)
alike = correlate(energy, energy, mode="full", method="fft")[len(energy) - 1:]
alike /= alike[0]
shortest, longest = int(0.08 * fs), int(0.30 * fs)
part = alike[shortest:longest]
tops, _ = find_peaks(part)
best = np.max(part[tops])
beat = shortest + tops[part[tops] >= 0.8 * best][0]
wait = int(0.6 * beat)
peaks, _ = find_peaks(band, distance=wait)
heights = band[peaks]
level = 0.3 * np.median(heights[heights > np.percentile(heights, 80)])
marks, _ = find_peaks(band, height=level, distance=wait)
check, _ = analysis.beats_in(band, fs)
assert np.array_equal(marks, check), "drawing differs from the detector"
assert best >= 0.5, "piece not clear"

fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(6.3, 5.6), layout="constrained",
                                       gridspec_kw={"height_ratios": [1, 1, 1.1]})
lag_ms = np.arange(int(0.4 * fs)) / fs * 1000
ax_a.axvspan(80, 300, color=plotting.HAIRLINE, alpha=0.7, linewidth=0)
ax_a.plot(lag_ms, alike[:len(lag_ms)], color=plotting.BLUE, linewidth=1.0)
ax_a.axhline(0.8 * best, color=plotting.INK_2, linewidth=0.6, linestyle="--")
ax_a.axhline(0.5, color=plotting.AXIS, linewidth=0.6, linestyle=":")
ax_a.plot(beat / fs * 1000, alike[beat], "o", color=plotting.ORANGE, markersize=5)
ax_a.annotate("beat interval %.0f ms" % (beat / fs * 1000), (beat / fs * 1000, alike[beat]),
              xytext=(10, 6), textcoords="offset points", fontsize=7, color=plotting.ORANGE)
ax_a.text(84, -0.57, "search range 80 to 300 ms", fontsize=7, color=plotting.INK_2, va="bottom")
ax_a.text(296, 0.8 * best + 0.02, "0.8 × highest peak", fontsize=7, color=plotting.INK_2, ha="right", va="bottom")
ax_a.text(296, 0.48, "0.5: clear beat", fontsize=7, color=plotting.AXIS, ha="right", va="top")
ax_a.set_xlim(0, 400)
ax_a.set_ylim(-0.6, 1.12)
ax_a.set_xlabel("Shift (ms)")
ax_a.set_ylabel("Autocorrelation of\nthe band energy")

ts = t[first:last]
k = (ts >= SHOW_S) & (ts < SHOW_S + LENGTH_S)
ax_b.plot(ts[k] - SHOW_S, band[k], color=plotting.BLUE, linewidth=0.8)
ax_b.axhline(level, color=plotting.INK_2, linewidth=0.6, linestyle="--")
ax_b.text(0.15, level + 5, "threshold", fontsize=7, color=plotting.INK_2, ha="center", va="bottom")
m = marks[(ts[marks] >= SHOW_S) & (ts[marks] < SHOW_S + LENGTH_S)]
ax_b.plot(ts[m] - SHOW_S, band[m], "v", color=plotting.ORANGE, markersize=4)
ax_b.set_ylabel("20 to 90 Hz band (µV)")

ecg = rec.ecg_filtered()
ke = (t >= SHOW_S) & (t < SHOW_S + LENGTH_S)
ax_c.plot(t[ke] - SHOW_S, ecg[ke], color=plotting.BLUE, linewidth=0.8)
rf = r_final[(t[r_final] >= SHOW_S) & (t[r_final] < SHOW_S + LENGTH_S)]
ax_c.plot(t[rf] - SHOW_S, ecg[rf], "v", color=plotting.ORANGE, markersize=4)
ax_c.set_ylabel("ECG (µV)")
ax_c.set_xlabel("Time (s)")
for ax in (ax_b, ax_c):
    ax.set_xlim(0, LENGTH_S)
for ax, text in zip((ax_a, ax_b, ax_c), "ABC"):
    plotting.letter(ax, text)
fig.align_ylabels([ax_a, ax_b, ax_c])
plotting.save(fig, "r_detection", "thesis")
print("piece %.0f-%.0f s: highest peak %.2f, beat interval %.1f ms (%.0f per min), wait %.0f ms, %d R waves in the piece"
      % (t[first], t[last - 1], best, beat / fs * 1000, 60 * fs / beat, wait / fs * 1000, len(marks)))
