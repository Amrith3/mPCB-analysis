"""The murine waveform and what each software filter does to its QRS, on the recordings since 24 Sep
(outputs/filter_effect.csv).

Waveform: the averaged beat with the mains fitted out (Recording.ecg_without_mains), read between samples
on a 0.25 ms grid around the R times: J peak (5-25 ms after R) and its height in % of R, the first time
after J at which the trace is within 10 % of the R height, and the lowest point 2-8 ms before R in % of R.

Each filter is changed on its own, with the mains notches (50 Hz and its harmonics) always on, and
compared with the notches alone:
- high-pass at 0.5, 3 and 5 Hz, and low-pass at 150, 100 and 40 Hz (4th-order Butterworth,
  forwards and backwards, so the beats are not shifted)
- QRS height: highest minus lowest point of the averaged beat from -15 to +25 ms around R; the
  beats are lined up on their R times read between samples (analysis.r_times) on a 0.25 ms grid
  and their median is taken
Recordings used: at least 60 s, the beat clear in at least 80 % of the 30 s pieces and an ECG SNR
above 0 dB (outputs/quality.csv), so the beat is measured and not the noise.
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import filters  # noqa: E402
from mpcb.recording import Recording, all_files, output  # noqa: E402

LAG_MS = np.arange(-40, 40.25, 0.25)
QRS = (LAG_MS >= -15) & (LAG_MS <= 25)
FILTERS = {"high-pass 0.5 Hz": ("highpass", 0.5), "high-pass 3 Hz": ("highpass", 3), "high-pass 5 Hz": ("highpass", 5),
           "low-pass 150 Hz": ("lowpass", 150), "low-pass 100 Hz": ("lowpass", 100), "low-pass 40 Hz": ("lowpass", 40)}


def averaged(x, t, r_t):
    read = CubicSpline(t, x)
    ok = (r_t + LAG_MS[0] / 1000 > t[0]) & (r_t + LAG_MS[-1] / 1000 < t[-1])
    return np.median(read(r_t[ok, None] + LAG_MS / 1000), axis=0)


rows = []
for f in all_files():
    with contextlib.redirect_stdout(io.StringIO()):
        rec = Recording(f)
        pieces, snr, _, _, _ = rec.beat_quality()
        r = rec.r_waves()
        r_t = rec.r_times(r)
    clear = sum(c for _, _, c in pieces) / len(pieces)
    if rec.t_ecg[-1] - rec.t_ecg[0] < 60 or clear < 0.8 or np.nanmedian(snr) <= 0:
        continue
    fs, t = rec.fs_ecg, rec.t_ecg
    r_t = r_t[~np.isnan(r_t)]
    ref = filters.notches(rec.ecg, fs, filters.MAINS_HZ)
    base = averaged(ref - np.median(ref), t, r_t)
    row = {"Recording": os.path.basename(f)[11:26], "QRS, notches only (µV)": round(float(np.ptp(base[QRS])))}
    lag = np.arange(-40, 40.25, 0.25)
    beat = averaged(rec.ecg_without_mains(), t, r_t)
    top = beat[np.argmin(np.abs(lag))]
    j = (lag >= 5) & (lag <= 25)
    j_ms = lag[j][np.argmax(beat[j])]
    later = lag > j_ms
    row.update({"J after R (ms)": float(j_ms), "J (% of R)": round(100 * beat[j].max() / top),
                "back within 10 % of R (ms)": float(lag[later][np.argmax(np.abs(beat[later]) < 0.1 * top)]),
                "dip before R (% of R)": round(100 * beat[(lag >= -8) & (lag <= -2)].min() / top)})
    for name, (kind, fc) in FILTERS.items():
        y = sosfiltfilt(butter(4, fc, kind, fs=fs, output="sos"), ref)
        beat = averaged(y, t, r_t)
        row[name + ": QRS (%)"] = round(100 * (np.ptp(beat[QRS]) / np.ptp(base[QRS]) - 1), 1)
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(output("filter_effect.csv"), index=False, encoding="utf-8-sig")
print(table.to_string(index=False))
print("\nrange over", len(table), "recordings:")
for c in table.columns[1:]:
    print("  %-34s %6.1f to %6.1f" % (c, table[c].min(), table[c].max()))
