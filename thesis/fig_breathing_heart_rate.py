"""Thesis figure: breathing and heart rate as the dose changes. (A) dose of Mouse 1, run 2; (B) its
breaths, single and the 30 s median; (C) its heart rate every 10 s; (D, E) breathing and heart rate at 1, 2 and 4 %,
mean of the last 2 min, in the three runs that went through all doses.

    py -3.13 thesis/fig_breathing_heart_rate.py      saves outputs/thesis/breathing_heart_rate.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting, sessions, stats  # noqa: E402
from mpcb.plotting import AXIS, BLUE, ORANGE  # noqa: E402

SESSION = "26 Oct, 30 g"
RUNS = [("22 Oct, 30 g", "Mouse 1, run 1", BLUE), ("26 Oct, 30 g", "Mouse 1, run 2", ORANGE),
        ("22 Oct, 25 g", "Mouse 2, run 3", "#2f9e6b")]

plotting.figure_style()
plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.titleweight": "bold", "axes.titlelocation": "left"})
with contextlib.redirect_stdout(io.StringIO()):
    v = sessions.dose_averages(SESSION)["v"]
    tb, rb = sessions.Session(SESSION).breaths()
    per_dose = {key: stats.per_dose(key, [run for run, _, _ in RUNS]) for key in ("hr", "breathing")}
ep = sessions.epochs(v)
changes = [start / 60 for _, start, _ in ep[1:]]
median_30s = np.array([np.median(rb[np.abs(tb - x) < 15]) if np.sum(np.abs(tb - x) < 15) >= 3 else np.nan for x in v["t"]])

fig = plt.figure(figsize=(6.3, 5.0))
gs = fig.add_gridspec(3, 2, width_ratios=[2.2, 1], left=0.09, right=0.985, top=0.95, bottom=0.08, hspace=0.6, wspace=0.32)
a = fig.add_subplot(gs[0, 0])
xs, ys = [], []
for level, start, end in ep:
    xs += [start / 60, end / 60]
    ys += [level, level]
a.fill_between(xs, ys, color="#ecebe6", step=None)
a.plot(xs, ys, color="#2b2b2b", linewidth=1)
a.set_title("A  Isoflurane dose, Mouse 1, run 2")
a.set_ylabel("Isoflurane (%)")
a.set_yticks([0, 1, 2, 4])
a.set_xlim(0, v["end"] / 60)
a.set_xlabel("Time (min)")

b = fig.add_subplot(gs[1, 0], sharex=a)
b.plot(tb / 60, rb, ".", color=AXIS, markersize=1.4, markeredgewidth=0, label="single breaths")
b.plot(v["t"] / 60, median_30s, color=BLUE, linewidth=1.2, label="median of the breaths in 30 s")
b.set_title("B  Breathing")
b.set_ylabel("Breathing (per min)")
b.set_ylim(0, 260)
b.set_xlabel("Time (min)")
b.legend(loc="upper center", ncol=2, fontsize=7, markerscale=4, frameon=False)

c = fig.add_subplot(gs[2, 0], sharex=a)
tm, y = sessions.with_gaps(v, "hr")
c.plot(tm, y, color=BLUE, linewidth=1.2)
c.set_title("C  Heart rate")
c.set_ylabel("Heart rate (per min)")
c.set_xlabel("Time (min)")
for ax in (b, c):
    for x in changes:
        ax.axvline(x, color="#9a9994", linewidth=0.8, zorder=0)

for row, (key, title, ylabel) in enumerate([("breathing", "D  All three runs", "Breathing (per min)"),
                                            ("hr", "E  All three runs", "Heart rate (per min)")], start=1):
    ax = fig.add_subplot(gs[row, 1])
    for i, (_, label, colour) in enumerate(RUNS):
        ax.plot([1, 2, 4], [per_dose[key][lv][i] for lv in (1, 2, 4)], "o-", color=colour, markersize=3, label=label)
    ax.set_title(title)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Isoflurane (%)")
    ax.set_ylabel(ylabel)
leg = fig.add_subplot(gs[0, 1])
leg.set_axis_off()
for _, label, colour in RUNS:
    leg.plot([], [], "o-", color=colour, markersize=3, label=label)
leg.legend(loc="center", fontsize=8, frameon=False)
plotting.save(fig, "breathing_heart_rate", "thesis")
print("saved; per dose", {k: np.round([per_dose[k][lv] for lv in (1, 2, 4)], 0).tolist() for k in per_dose})
