"""Thesis figure: frequency bands of the ECG against the band our board records. One log frequency axis;
each band is drawn from its lowest to its highest frequency. Ours are red bars, published mouse bands
blue lines, published human bands grey lines. The board's band is shaded: the -3 dB points measured on
the board with the chip's test signal (Section 5.1), the two 0.5 Hz high-passes in series at about
0.8 Hz and the 153.6 Hz low-pass at about 162 Hz.

    py -3.13 thesis/fig_ecg_bands.py      saves outputs/thesis/ecg_bands.png and .pdf

Ours:
  Whole ECG: the averaged beat of every stretch at one dose in the three runs that went through 1, 2 and
  4 % (stats.RUNS, sessions.dose_averages: mains fitted out, 3 Hz high-pass, last 2 min). The beat is
  read every 1/8192 s (cubic spline), the straight line through its ends is taken off, then FFT; the
  band reaches up to the frequency below which 98 % of the energy lies, as Ai et al. (1996) give the
  mouse ECG. The median over the stretches is drawn.
  Heart rate: the 10 s values of all five isoflurane runs (sessions.vitals), 1st to 99th percentile.
  HRV: from 0.15 Hz, as published for the mouse, up to half the slowest heart rate, because one R-R
  interval per beat holds no rhythm faster than half the heart rate.
Published: Kligfield et al. 2007 (diagnostic 0.05-150 Hz, monitor high cut 40 Hz, slowest human heart rate
40 per minute); Bhadouria et al. 2025 (fastest human heart rate 3.3 Hz, mouse heart rate 4-11 Hz);
Sedaghat et al. 2017 (implanted telemetry 1-200 Hz, high-frequency QRS 200-500 Hz); Ai et al. 1996 (98 %
of the mouse ECG's power below 300 Hz); Shaffer & Ginsberg 2017 (human HRV 0.04-0.4 Hz); Tomsits et al.
2023 (mouse HRV 0.15-5 Hz).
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting, sessions, stats  # noqa: E402

BOARD_HZ = (0.8, 162)                 # measured -3 dB points (Section 5.1)
RED, GREY = "#c0392b", "#8a8984"
LEFT, RIGHT = 0.02, 2000              # axis limits (Hz)


def beat_spectrum(t_ms, beat):
    """Frequencies (Hz) and energy spectrum of an averaged beat: read every 1/8192 s, the straight line
    through its ends taken off, zeros added to 2^17 points, FFT."""
    wave = CubicSpline(t_ms, beat)(np.arange(t_ms[0], t_ms[-1], 1000 / 8192))
    wave = wave - np.linspace(wave[0], wave[-1], len(wave))
    return np.fft.rfftfreq(2 ** 17, 1 / 8192), np.abs(np.fft.rfft(wave, 2 ** 17)) ** 2


def power_top(f, energy, share=0.98):
    """The frequency (Hz) below which the share of the energy lies."""
    total = np.cumsum(energy)
    return f[np.searchsorted(total / total[-1], share)]


# ours
tops = []
with contextlib.redirect_stdout(io.StringIO()):
    for run in stats.RUNS:
        d = sessions.Session(run).dose_averages()
        tops += [power_top(*beat_spectrum(d["t_ecg"], dose["beat"])) for dose in d["doses"]]
    rates = np.concatenate([sessions.Session(name).vitals()["hr"] for name in sessions.SESSIONS])
heart = np.nanpercentile(rates, [1, 99]) / 60
top = float(np.median(tops))
print("98 %% of the averaged beat's power below %.0f Hz (median of %d stretches, %.0f to %.0f)"
      % (top, len(tops), min(tops), max(tops)))
print("heart rate 1st-99th percentile %.1f-%.1f per minute = %.2f-%.2f Hz; HRV up to %.2f Hz"
      % (heart[0] * 60, heart[1] * 60, heart[0], heart[1], heart[0] / 2))


def text(value):
    return "%g" % float("%.2g" % value) if value < 10 else "%.0f" % value


# rows: (group, label, [(kind, low, high, label)]); kind "ours", "mouse" or "human"; low 0 = from 0 Hz
ROWS = [
    ("Recorders", "Diagnostic ECG, human", [("human", 0.05, 150, "0.05–150")]),
    ("Recorders", "Clinical monitor, human", [("human", 0, 40, "up to 40")]),
    ("Recorders", "Implanted telemetry, mouse", [("mouse", 1, 200, "1–200")]),
    ("Recorders", "This board, −3 dB", [("ours", *BOARD_HZ, "0.8–162")]),
    ("ECG waveform: must lie inside the band", "Whole ECG, 98 % of the power",
     [("mouse", 0, 300, "0–300"), ("ours", 0, top, "0–" + text(top))]),
    ("ECG waveform: must lie inside the band", "High-frequency QRS", [("mouse", 200, 500, "200–500")]),
    ("Rhythms: read from the R-wave times", "Heart rate",
     [("human", 0.67, 3.3, "0.67–3.3"), ("mouse", 4, 11, "4–11"),
      ("ours", *heart, "%s–%s" % (text(heart[0]), text(heart[1])))]),
    ("Rhythms: read from the R-wave times", "Heart-rate variability",
     [("human", 0.04, 0.4, "0.04–0.4"), ("mouse", 0.15, 5, "0.15–5"), ("ours", 0.15, heart[0] / 2, "0.15–" + text(heart[0] / 2))]),
]
COLOUR = {"ours": RED, "mouse": plotting.BLUE, "human": GREY}

plotting.figure_style()
fig, ax = plt.subplots(figsize=(6.3, 4.2), layout="constrained")
ax.axvspan(*BOARD_HZ, color=RED, alpha=0.08, linewidth=0)
for x in BOARD_HZ:
    ax.axvline(x, color=RED, linewidth=0.6, alpha=0.6)
y, ticks, labels, group = 0.0, [], [], None
for g, label, bands in ROWS:
    if g != group:
        y -= 0.5 if group else 0.2
        ax.text(LEFT, y, g, fontsize=8, fontweight="bold", va="center", ha="left")
        y -= 0.7
        group = g
    n = len(bands)
    for k, (kind, lo, hi, lab) in enumerate(bands):
        yy = y - (k - (n - 1) / 2) * 0.32
        start = (LEFT if kind == "ours" else LEFT * 1.2) if lo == 0 else lo
        if kind == "ours":
            ax.plot([start, hi], [yy, yy], color=RED, linewidth=4.5, solid_capstyle="butt")
        else:
            ax.plot([start, hi], [yy, yy], color=COLOUR[kind], linewidth=1.5)
            ax.plot([hi] if lo == 0 else [lo, hi], [yy] * (1 if lo == 0 else 2), "o", color=COLOUR[kind], markersize=3.2)
        if lo == 0 and kind != "ours":
            ax.annotate("", (LEFT * 1.05, yy), (LEFT * 1.6, yy),
                        arrowprops=dict(arrowstyle="-|>", color=COLOUR[kind], linewidth=1.2, mutation_scale=8))
        ax.text(hi * 1.12, yy, lab, fontsize=7, va="center", color=plotting.INK_2)
    ticks.append(y)
    labels.append(label)
    y -= 1.0
ax.set_yticks(ticks, labels, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.grid(False, axis="y")
ax.set_xscale("log")
ax.set_xlim(LEFT, RIGHT)
ax.set_ylim(y + 0.4, 0.3)
ax.xaxis.set_major_formatter(plotting.plain)
ax.set_xlabel("Frequency (Hz)")
for side in ("left", "right", "top"):
    ax.spines[side].set_visible(False)
ax.text(np.sqrt(BOARD_HZ[0] * BOARD_HZ[1]), 0.55, "recorded by this board", fontsize=7, color=RED, ha="center", va="bottom")
handles = [plt.Line2D([], [], color=GREY, marker="o", markersize=3.2, linewidth=1.5, label="human, published"),
           plt.Line2D([], [], color=plotting.BLUE, marker="o", markersize=3.2, linewidth=1.5, label="mouse, published"),
           plt.Line2D([], [], color=RED, linewidth=4.5, label="mouse, this work")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
plotting.save(fig, "ecg_bands", "thesis")
