"""Each mains notch tried on its own: the mains and the ECG it removes, in FILE and as the median
of the isoflurane recordings with a usable ECG (thesis Table 5.1).

The ECG removed is measured on the ECG with the mains fitted out (filters.mains_fitted_out),
which itself costs about 1-2 % of the QRS. The two recordings with the heating pad on mains power
(22 Oct 15:49:50 and 15:51:23) are left out of the median: no notch recovers their ECG.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb.recording import Recording, all_files  # noqa: E402

rec = Recording()
fs = rec.fs_ecg
recorded = filters.ecg_highpass(rec.ecg, fs)
clean = filters.ecg_highpass(filters.mains_fitted_out(rec.ecg, fs), fs)
r = analysis.r_waves(rec.ecg, fs)
if len(r) < 10:
    raise SystemExit("Fewer than 10 R waves found: the averaged beats cannot be made.")

half = int(0.1 * fs)
t_ms = 1000 * np.arange(-half, half) / fs
qrs_part = (t_ms >= -15) & (t_ms <= 25)
tried = filters.notch_frequencies(fs, filters.MAINS_HZ)


def qrs(beat):
    """QRS size of an averaged beat (µV): highest minus lowest point around R."""
    return np.max(beat[qrs_part]) - np.min(beat[qrs_part])



beat_before = analysis.averaged(clean, r, half)
for f0 in tried:
    after = filters.notch(clean, fs, f0)
    removed = clean - after
    mains = recorded - filters.notch(recorded, fs, f0) - removed
    beat_after = analysis.averaged(after, r, half)
    change = 100 * (qrs(beat_after) / qrs(beat_before) - 1)
    if f0 in filters.NOTCH_HZ:
        title = str(f0) + " Hz notch (used)"
    else:
        title = str(f0) + " Hz notch (not used)"
    print(title + ": removes", round(np.std(mains), 1), "µV RMS of mains and", round(np.std(removed), 1),
          "µV RMS of ECG; QRS", round(change, 1), "%")

used = filters.notches(clean, fs)
beat_used = analysis.averaged(used, r, half)
print("the notches used together", filters.notch_frequencies(fs), "Hz: QRS", round(100 * (qrs(beat_used) / qrs(beat_before) - 1), 1), "%")

HEATING_PAD = ("mice_anest_20261022_154950.csv", "mice_anest_20261022_155123.csv")
table = {f0: [] for f0 in tried}
for path in all_files():
    if os.path.basename(path).endswith(HEATING_PAD):
        continue
    rec = Recording(path)
    rec_fs = rec.fs_ecg
    rec_recorded = filters.ecg_highpass(rec.ecg, rec_fs)
    rec_clean = filters.ecg_highpass(filters.mains_fitted_out(rec.ecg, rec_fs), rec_fs)
    rec_r = analysis.r_waves(rec.ecg, rec_fs)
    if len(rec_r) < 10:
        continue
    before = qrs(analysis.averaged(rec_clean, rec_r, half))
    for f0 in filters.notch_frequencies(rec_fs, filters.MAINS_HZ):
        if f0 not in table:
            continue
        after = filters.notch(rec_clean, rec_fs, f0)
        removed = rec_clean - after
        mains = rec_recorded - filters.notch(rec_recorded, rec_fs, f0) - removed
        table[f0].append((np.std(mains), np.std(removed), 100 * (qrs(analysis.averaged(after, rec_r, half)) / before - 1)))
print("Median of the %d recordings with a usable ECG:" % len(table[50]))
for f0 in tried:
    if not table[f0]:
        continue
    m = np.median(np.array(table[f0]), axis=0)
    print("  %g Hz notch: %.1f µV RMS of mains, %.1f µV RMS of ECG removed; QRS %+.1f %%" % (f0, *m))
