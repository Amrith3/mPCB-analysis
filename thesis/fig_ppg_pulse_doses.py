"""Thesis figure: the averaged PPG pulse of Mouse 1, run 2, at each dose (1, 2, 4 and 0 %).

Heart band in % of the light level, averaged on the R waves over the last 2 min at each dose
(sessions.dose_averages). The orange line and number give the pulse size, in % of its size at 1 %.

    py -3.13 thesis/fig_ppg_pulse_doses.py      saves outputs/thesis/ppg_pulse_doses.png and .pdf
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
from mpcb import plotting, sessions  # noqa: E402
from mpcb.plotting import AXIS, BLUE, ORANGE  # noqa: E402

plotting.figure_style()
plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.titleweight": "bold", "axes.titlelocation": "left"})
with contextlib.redirect_stdout(io.StringIO()):
    d = sessions.dose_averages("26 Oct, 30 g", ppg_ms=(-50, 200))
after = d["t_ppg"] > 0
sizes = [np.max(c["pulse"][after]) - np.min(c["pulse"]) for c in d["doses"]]
fig, axes = plt.subplots(1, len(d["doses"]), figsize=(6.3, 2.4), sharey=True, layout="constrained")
for i, (ax, c, size) in enumerate(zip(axes, d["doses"], sizes)):
    y = c["pulse"] - np.min(c["pulse"])
    i_max = int(np.flatnonzero(after)[np.argmax(y[after])])
    ax.plot(d["t_ppg"], y, color=BLUE, linewidth=1)
    ax.axvline(0, color=AXIS, linewidth=0.6, linestyle=":")
    ax.plot([d["t_ppg"][i_max]] * 2, [0, y[i_max]], color=ORANGE, linewidth=1.2)
    ax.text(d["t_ppg"][i_max] + 4, y[i_max], "%.0f %%" % (100 * size / sizes[0]), fontsize=7, color=ORANGE, va="bottom")
    ax.set_title("%s  %g %%" % ("ABCD"[i], c["level"]))
    ax.set_xlim(-50, 200)
    ax.set_ylim(0, max(sizes) * 1.3)
    ax.set_xlabel("Time from R (ms)")
axes[0].set_ylabel("PPG pulse (% of the light)")
plotting.save(fig, "ppg_pulse_doses", "thesis")
for c, size in zip(d["doses"], sizes):
    print("%g %%: %.3f %% of the light, %.0f %% of 1 %%, %d beats" % (c["level"], size, 100 * size / sizes[0], c["beats"]))
