"""Stability of the skin temperature readings in every isoflurane recording and every human bench recording.

The firmware asks the STS40 for a high-repeatability single-shot reading every 100 ms and keeps a reading only
when its CRC is right, so the stored series is resampled to one value per 100 ms first. Per recording:
  noise  standard deviation of the readings about a 10 s running median (reading-to-reading scatter)
  step   standard deviation of the 100 ms differences / sqrt(2), the same scatter without any trend
  drift  slope of a straight line through the whole recording (°C/min)
  stuck  longest run of identical 100 ms values (s); a frozen sensor would show a long run

    py -3.13 thesis/temperature_stability.py      prints one line per recording and the ranges
"""
import contextlib
import glob
import io
import os
import sys

import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from bench_recordings import FOLDER, load  # noqa: E402
from mpcb.recording import Recording, unzip  # noqa: E402
from mpcb.sessions import SESSIONS, files  # noqa: E402

STEP = 0.1     # s, the firmware's reading interval


def stats(t, x):
    ok = ~np.isnan(x)
    t, x = t[ok], x[ok]
    bins = np.floor((t - t[0]) / STEP).astype(int)
    _, first = np.unique(bins, return_index=True)
    y = x[first]
    noise = np.std(y - median_filter(y, size=int(10 / STEP), mode="nearest"))
    step = np.std(np.diff(y)) / np.sqrt(2)
    drift = np.polyfit(np.arange(len(y)) * STEP / 60, y, 1)[0]
    change = np.flatnonzero(np.diff(y) != 0)
    runs = np.diff(np.concatenate(([0], change + 1, [len(y)])))
    return len(y) * STEP / 60, y.mean(), noise, step, drift, runs.max() * STEP


def report(label, rows):
    a = np.array([r[1:] for r in rows])
    print("%s: %d recordings, %.0f min; noise %.3f-%.3f °C (median %.3f), step %.3f-%.3f °C, drift %+.3f to %+.3f °C/min, "
          "longest unchanged %.1f s" % (label, len(a), a[:, 0].sum(), a[:, 2].min(), a[:, 2].max(), np.median(a[:, 2]),
                                       a[:, 3].min(), a[:, 3].max(), a[:, 4].min(), a[:, 4].max(), a[:, 5].max()))


mouse = []
for name in SESSIONS:
    for f in files(name):
        with contextlib.redirect_stdout(io.StringIO()):
            r = Recording(f)
        row = (os.path.basename(f),) + stats(r.t_temp, r.temp_c)
        mouse.append(row)
        print("%-34s %5.1f min  mean %5.2f  noise %.3f  step %.3f  drift %+.3f  stuck %.1f s" % row)
human = []
unzip("human_bench")
for f in sorted(glob.glob(os.path.join(FOLDER, "h_*.csv"))):
    rec = load(f)
    t = rec["tp"][:len(rec["temp"])]
    row = (os.path.basename(f),) + stats(t, rec["temp"])
    human.append(row)
    print("%-34s %5.1f min  mean %5.2f  noise %.3f  step %.3f  drift %+.3f  stuck %.1f s" % row)
report("Mouse, isoflurane", mouse)
report("Human finger, bench", human)
