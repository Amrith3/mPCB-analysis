"""Thesis figure: the isoflurane dose and the skin temperature over Mouse 1, run 2.

    py -3.13 thesis/fig_skin_temperature.py      saves outputs/thesis/skin_temperature.png and .pdf
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import plotting, sessions  # noqa: E402
from mpcb.plotting import BLUE  # noqa: E402

plotting.figure_style()
plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "axes.titleweight": "bold", "axes.titlelocation": "left"})
with contextlib.redirect_stdout(io.StringIO()):
    d = sessions.dose_averages("26 Oct, 30 g")
v = d["v"]
ep = sessions.epochs(v)
o = np.argsort(d["t_temp"])
tt, temp = d["t_temp"][o] / 60, d["temp"][o]
smooth = uniform_filter1d(temp, 10)

fig, (a, b) = plt.subplots(2, 1, figsize=(6.3, 3.6), sharex=True, height_ratios=[1, 1.6], layout="constrained")
xs, ys = [], []
for level, start, end in ep:
    xs += [start / 60, end / 60]
    ys += [level, level]
a.fill_between(xs, ys, color="#ecebe6")
a.plot(xs, ys, color="#2b2b2b", linewidth=1)
a.set_title("A  Isoflurane dose")
a.set_ylabel("Isoflurane (%)")
a.set_yticks([0, 1, 2, 4])
a.tick_params(labelbottom=True)
a.set_xlabel("Time (min)")
b.plot(tt, temp, color=BLUE, linewidth=0.5, alpha=0.3)
b.plot(tt, smooth, color=BLUE, linewidth=1.2)
for _, start, _ in ep[1:]:
    b.axvline(start / 60, color="#9a9994", linewidth=0.8, zorder=0)
b.set_title("B  Skin temperature, Mouse 1, run 2")
b.set_ylabel("Skin temperature (°C)")
b.set_xlabel("Time (min)")
b.set_xlim(0, v["end"] / 60)
plotting.save(fig, "skin_temperature", "thesis")
print("temperature %.1f to %.1f °C in %.0f min" % (smooth[0], smooth[-1], tt[-1]))
