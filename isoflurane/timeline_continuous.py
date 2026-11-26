"""One isoflurane session over time: dose, heart rate, breathing rate, perfusion index, skin temperature.

Solid lines join values at most 1 min apart. A thin dashed line joins the values across longer gaps
(windows without a value), so each trace reads as one continuous curve; the dashes are not measurements.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting, sessions  # noqa: E402
from mpcb.recording import output  # noqa: E402

SESSION = "26 Oct, 30 g"

v = sessions.vitals(SESSION)
stretches = sessions.epochs(v)
print(SESSION + ", median of the last 2 min at each dose (quartiles):")
for level, start, end in stretches:
    line = "  %g %% (%.1f-%.1f min):" % (level, start / 60, end / 60)
    for key, unit in [("hr", "beats/min"), ("breathing", "breaths/min"), ("pi", "%"), ("temp", "°C")]:
        s = sessions.steady(v, key, start, end)
        line += "  %s -" % key if s is None else "  %s %.3g (%.3g-%.3g) %s" % (key, *s, unit)
    print(line)

plotting.figure_style()
rows = [("hr", "Heart rate\n(beats/min)"),
        ("breathing", "Breathing rate\n(breaths/min)"),
        ("pi", "Perfusion index\n(%)"),
        ("temp", "Skin temperature\n(°C)")]
fig, axes = plt.subplots(len(rows) + 1, 1, figsize=(6.3, 7.2), sharex=True, layout="constrained",
                         gridspec_kw={"height_ratios": [0.55] + [1] * len(rows)})

ax = axes[0]
when = [c[0] / 60 for c in v["changes"]] + [v["end"] / 60]
level = [c[1] for c in v["changes"]]
ax.stairs(level, when, color=plotting.INK, linewidth=1.2, baseline=None)
ax.stairs(level, when, color=plotting.HAIRLINE, fill=True, alpha=0.6)
for lvl, start, end in stretches:
    ax.text((start + end) / 120, lvl, "%g %%" % lvl, ha="center", va="bottom", color=plotting.INK_2)
ax.set_ylabel("Isoflurane\n(%)")
ax.set_ylim(0, np.nanmax(level) * 1.35)
ax.set_yticks(sorted(set(lvl for lvl in level if not np.isnan(lvl))))
ax.grid(False)
plotting.letter(ax, "A")

for i, (key, label) in enumerate(rows):
    ax = axes[i + 1]
    t, y = sessions.with_gaps(v, key)
    if len(y):
        known = ~np.isnan(v[key])
        ax.plot(v["t"][known] / 60, v[key][known], color=plotting.BLUE, linewidth=0.8, linestyle=(0, (2.5, 2)),
                alpha=0.7)                                  # across the gaps
        ax.plot(t, y, color=plotting.BLUE)
    else:
        ax.text(0.5, 0.5, "no values (no usable PPG)", transform=ax.transAxes, ha="center", color=plotting.INK_2)
    ax.set_ylabel(label)
    plotting.letter(ax, "BCDE"[i])

for ax in axes:
    for lvl, start, end in stretches[1:]:
        ax.axvline(start / 60, color=plotting.AXIS, linewidth=0.5, zorder=0)
axes[-1].set_xlabel("Time (min)")
axes[-1].set_xlim(0, v["end"] / 60)
fig.align_ylabels(axes)

fig.savefig(output("isoflurane", "timeline_continuous.png"), dpi=300)
plt.show()
