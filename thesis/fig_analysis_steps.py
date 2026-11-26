"""Thesis figure: flow chart of the offline analysis, from loading a recording to the summary per dose.
The shared steps are grey; the ECG, PPG and temperature branches carry the colours the signals have in the
other figures (ECG blue, PPG orange, temperature green).

    py -3.13 thesis/fig_analysis_steps.py      saves outputs/thesis/analysis_steps.png and .pdf
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting  # noqa: E402

# (edge and title colour, fill)
GREY = ("#4a4944", "#f1f0ec")
ECG = ("#1f5fae", "#e6effa")
PPG = ("#c4501f", "#fdece4")
TEMP = ("#2e7d4f", "#e5f3ea")

plotting.figure_style()
fig = plt.figure(figsize=(7.0, 5.8))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 83)
ax.set_axis_off()


def box(x0, top, w, h, title, lines, colours):
    edge, fill = colours
    ax.add_patch(Rectangle((x0, top - h), w, h, facecolor=fill, edgecolor=edge, linewidth=0.9))
    n = len(lines)
    mid = top - h / 2
    ax.text(x0 + w / 2, mid + 1.15 * n, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=edge)
    for i, line in enumerate(lines):
        ax.text(x0 + w / 2, mid + 1.15 * n - 2.3 * (i + 1), line, ha="center", va="center", fontsize=7.4,
                color=plotting.INK)
    return x0 + w / 2, top, top - h


def arrow(x, y0, y1, colour=plotting.INK):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))


# shared steps
H = 7.4
c, _, b1 = box(19, 82.5, 62, H, "Data import", ["Settings header, raw samples and annotations"], GREY)
_, t2, b2 = box(19, 72.2, 62, H, "Unit conversion",
                ["ECG: counts to µV; PPG: counts to nA; PPG aligned to the ECG time base"], GREY)
arrow(c, b1, t2)
_, t3, b3 = box(19, 61.9, 62, H, "Quality assessment", ["Data gaps, clipping, mains fraction, sensor contact"], GREY)
arrow(c, b2, t3)

# three branches
cols = [(1, ECG,
         [("ECG filtering", ["High-pass 3 Hz", "Notches at 50 Hz and 150 Hz"]),
          ("R-wave detection", ["Band energy 20–90 Hz", "R–R accepted from 80 to 300 ms"]),
          ("Parameter extraction", ["Heart rate every 10 s", "Averaged beat: P, PQ, QRS"])]),
        (35.5, PPG,
         [("PPG filtering (infrared)", ["Low-pass 32 Hz", "Cardiac band 4–11 Hz", "Respiratory band 0.15–3.5 Hz"]),
          ("Pulse and respiration", ["Pulse averaged on the R waves", "Respiration by autocorrelation"]),
          ("Parameter extraction", ["Respiratory rate, perfusion index", "every 10 s (30 s window)"])]),
        (70, TEMP,
         [("Temperature acquisition", ["One reading per 100 ms"]),
          ("Smoothing", ["Median over 10 s"]),
          ("Parameter extraction", ["Skin temperature every 10 s"])])]
W, BRANCH = 29, 51.5
tops, heights = [48.5, 34.0, 21.3], [11.3, 9.4, 9.4]
ax.plot([15.5, 84.5], [BRANCH, BRANCH], color=plotting.INK, lw=0.9)
ax.plot([c, c], [b3, BRANCH], color=plotting.INK, lw=0.9)
ends = []
for x0, colours, steps in cols:
    xc = x0 + W / 2
    arrow(xc, BRANCH, tops[0], colours[0])
    prev = None
    for (title, lines), top, h in zip(steps, tops, heights):
        _, t, bottom = box(x0, top, W, h, title, lines, colours)
        if prev is not None:
            arrow(xc, prev, t, colours[0])
        prev = bottom
    ends.append((xc, prev, colours[0]))

# R times from the ECG to the PPG branch
y_r = tops[1] - heights[1] / 2
ax.annotate("", xy=(35.5, y_r), xytext=(30, y_r),
            arrowprops=dict(arrowstyle="-|>", color=ECG[0], lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))
ax.text(32.75, y_r + 0.9, "R times", ha="center", va="bottom", fontsize=6.6, color=ECG[0])

# summary
_, t_end, _ = box(11.5, 9.4, 77, 9.0, "Dose segmentation and statistics",
                  ["Dose read from the annotations (e.g. “iso to 2”)",
                   "Last 2 min per dose: median, mean ± SD and CV, saved as figures and tables"], GREY)
for xc, bottom, colour in ends:
    arrow(xc, bottom, t_end, colour)

plotting.save(fig, "analysis_steps", "thesis")
print("saved analysis_steps")
