"""Numbers of thesis Section 5.5 from the infrared PPG of FILE (printed): the breathing peak and the heart-rate
peak in the amplitude spectrum of 60 s of the raw light, and the light averaged on the ECG R waves (median,
-150 to 150 ms).

    py -3.13 thesis/fig_ppg_heart_breath.py
"""
import contextlib
import io
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    rec = Recording(FILE)
t = rec.t_ecg
r = analysis.r_waves(rec.ecg, rec.fs_ecg)
ir, fp, tp = rec.ir_nA, rec.fs_ppg, rec.t_ppg

# spectrum of 60 s of the raw light: the breathing peak below 1.5 Hz, the heart-rate peak in 5-7.5 Hz
seg = (tp >= 100) & (tp < 160)
f = np.fft.rfftfreq(seg.sum(), 1 / fp)
amp = 2 * np.abs(np.fft.rfft(ir[seg] - np.mean(ir[seg]))) / seg.sum()
low = (f >= 0.1) & (f < 1.5)
fb = f[low][np.argmax(amp[low])]
band = (f >= 5) & (f <= 7.5)
fh = f[band][np.argmax(amp[band])]

# light averaged on the R waves
lp = filters.ppg_lowpass(ir, fp)
lp = lp - uniform_filter1d(lp, int(fp))
lags = np.arange(-150, 151, 2) / 1000
rt = t[r][(t[r] > tp[0] + 0.2) & (t[r] < tp[-1] - 0.2)]
pulse = np.median([np.interp(x + lags, tp, lp) for x in rt], axis=0)
pulse -= pulse.min()
print("breathing %.2f Hz, heart %.2f Hz, pulse %.1f nA (%.2f %% of the light) over %d R waves" % (
    fb, fh, np.ptp(pulse), 100 * np.ptp(pulse) / np.mean(ir), len(rt)))
