"""Does the R wave follow the breathing? Spearman correlation per run (Section 5.6).

For every run with a usable PPG that reached 4 %: the R height of every single beat (from the baseline,
thesis/pq_every_beat.measure, beats in noisy windows or with an irregular rhythm left out), its median in the
30 s around each 10 s step of sessions.vitals, against the breathing rate of that step.

    py -3.13 scripts/r_and_breathing.py      prints rho and the number of steps per run (takes a few minutes)
"""
import contextlib
import io
import os
import sys

import numpy as np
from scipy.stats import spearmanr

MAIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, MAIN)
sys.path.insert(0, os.path.join(MAIN, "thesis"))
from mpcb import sessions  # noqa: E402
from pq_every_beat import measure  # noqa: E402

RUNS = [("26 Oct, 30 g", "Mouse 1, run 2"), ("22 Oct, 30 g", "Mouse 1, run 1"),
        ("22 Oct, 25 g", "Mouse 2, run 3"), ("20 Oct", "Mouse 2, run 2")]

for name, run in RUNS:
    with contextlib.redirect_stdout(io.StringIO()):
        mm = measure(name)
    v = sessions.vitals(name)
    t = 60 * mm["t"]                                   # s on the run clock
    rules = dict(mm["rules"])
    ok = ~next(x for k, x in rules.items() if k.startswith("in a noisy")) & \
         ~next(x for k, x in rules.items() if k.startswith("irregular"))
    r_height, breathing = [], []
    for when, br in zip(v["t"], v["breathing"]):
        near = ok & (np.abs(t - when) < 15)
        if near.sum() >= 30 and np.isfinite(br):
            r_height.append(np.median(mm["r_amp"][near]))
            breathing.append(br)
    print("%s (%s): rho = %+.2f over %d steps" % (run, name, spearmanr(r_height, breathing)[0], len(r_height)))
