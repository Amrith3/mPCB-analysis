"""Perfusion index and red-to-infrared ratio of every recording with a usable PPG and a clear ECG
(outputs/red_ir_ratio.csv).

- pulse: the red and the infrared light, each low-passed at 32 Hz and band-passed to the heart band
  (4-11 Hz), averaged on the R waves of the ECG (analysis.averaged, 150 ms either side)
- perfusion index (%): peak to peak of the averaged pulse in % of the mean light (analysis.perfusion_index)
- ratio: perfusion index of red / perfusion index of infrared, the R of the saturation formula
- random: the 97.5th percentile of the infrared perfusion index of 200 averages on random times, the
  level a pulse must exceed to be a pulse; the ratio is only given where the infrared pulse exceeds it
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb.recording import Recording, all_files, output  # noqa: E402

rng = np.random.default_rng(0)
rows = []
for f in all_files():
    with contextlib.redirect_stdout(io.StringIO()):
        rec = Recording(f)
        if not rec.has_ppg:
            continue
        pieces = []
        r = rec.r_waves(pieces)
    if sum(c for _, _, c in pieces) < 0.8 * len(pieces) or len(r) < 50:
        continue
    fs = rec.fs_ppg
    half = int(0.15 * fs)
    centres = np.searchsorted(rec.t_ppg, rec.t_ecg[r])
    pi = {}
    for colour, light in (("IR", rec.ir_nA), ("red", rec.red_nA)):
        low = filters.ppg_lowpass(light, fs)
        heart = filters.heart_band(low, fs)
        pi[colour] = analysis.perfusion_index(heart, centres, low, half)
        if colour == "IR":
            noise = [analysis.perfusion_index(heart, np.sort(rng.integers(half, len(heart) - half, len(centres))), low, half)
                     for _ in range(200)]
            random_level = np.percentile(noise, 97.5)
    pulse = pi["IR"] > random_level
    rows.append({"Recording": os.path.basename(f)[11:26], "Beats": len(r),
                 "PI infrared (%)": round(pi["IR"], 3), "PI red (%)": round(pi["red"], 3),
                 "Random 97.5 % (%)": round(random_level, 3), "Pulse": "yes" if pulse else "no",
                 "Red/IR ratio": round(pi["red"] / pi["IR"], 2) if pulse else "-"})

table = pd.DataFrame(rows)
table.to_csv(output("red_ir_ratio.csv"), index=False, encoding="utf-8-sig")
print(table.to_string(index=False))
