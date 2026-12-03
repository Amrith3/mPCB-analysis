"""The six bench recordings on human skin (data/human_bench.zip, July to September 2026), analysed with
the same functions as the isoflurane recordings where they apply (outputs/bench_recordings.json).

The murine detector searches beat intervals of 80-300 ms only, so the human recordings get human
settings: R waves from the 8-25 Hz band (as the live detector), QRS from -60 to +60 ms, optical heart
band 0.7-3 Hz. A 30 s piece has a clear beat if at least 80 % of its R-R intervals lie within 20 % of
their median, and a clear optical pulse if the heart band repeats clearly at 0.33-1.5 s.
- heart rate: 60 / median R-R interval
- QRS: highest minus lowest point of the averaged beat from -60 to +60 ms around R, after the mains
  notches (50 Hz and its harmonics) and a 0.5 Hz high-pass
- optical pulse: the heart band averaged on the R waves, against 200 averages on random times
- samples lost without a gap (firmware of early September): the mains then shows above 50 Hz and the
  times are stretched by mains / 50, so the rates are not 1.1 % high

Two of the files (July) have no settings line (they are older than it), so this script reads the CSV itself
instead of with mpcb.recording.Recording.

    py -3.13 scripts/bench_recordings.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb.recording import DATA, output, unzip  # noqa: E402

FS = 512.0
FOLDER = os.path.join(DATA, "human_bench")


def load(path):
    """One recording as a dict: settings, ECG (µV, counts, times), PPG (counts, times), temperature,
    the beat-to-beat interval of the chip's own detector, the live heart rate and the notes."""
    with open(path) as f:
        first = f.readline()
    settings = dict(p.split("=", 1) for p in first.split() if "=" in p) if first.startswith("#") else {}
    d = pd.read_csv(path, comment="#", low_memory=False, on_bad_lines="skip")
    e, p = d[d["sample_type"] == "ECG"], d[d["sample_type"] == "PPG"]
    notes = []
    if "note" in d:
        k = d["note"].notna()
        notes = list(zip(d.loc[k, "time_s"], d.loc[k, "note"].astype(str)))
    rec = {"settings": settings, "t": e["time_s"].to_numpy(), "ecg": e["ecg_uv"].to_numpy(),
           "raw": e["ecg_raw"].to_numpy(), "tp": p["time_s"].to_numpy(), "ir": p["ir"].to_numpy(float),
           "red": p["red"].to_numpy(float), "temp": d["temp_c"].dropna().to_numpy(),
           "rtor": e["rtor_ms"].to_numpy(), "live_hr": e["hr_ecg_bpm"].to_numpy(),
           "live_ecg": e["ecg_filt_uv"].to_numpy(), "notes": notes}
    f, p = welch(rec["ecg"], fs=FS, nperseg=min(len(rec["ecg"]), int(32 * FS)))
    near = (f > 48) & (f < 52)
    rec["mains_hz"] = f[near][np.argmax(p[near])]
    if rec["mains_hz"] > 50.2:                          # samples lost without a gap: stretch the times
        rec["t"] = rec["t"][0] + (rec["t"] - rec["t"][0]) * rec["mains_hz"] / 50
    rec["fsp"] = (len(rec["tp"]) - 1) / (rec["tp"][-1] - rec["tp"][0])
    return rec


def averaged(x, t, times, ms):
    """Each beat of x around the times, read between samples on a 0.25 ms grid from ms[0] to ms[1]."""
    lag = np.arange(ms[0], ms[1] + 0.125, 0.25)
    ok = (times + lag[0] / 1000 > t[0]) & (times + lag[-1] / 1000 < t[-1])
    beats = CubicSpline(t, x)(times[ok, None] + lag / 1000)
    return lag, beats


def human_beats(ecg, t, fs=FS):
    """R waves of a human ECG and, per 30 s piece, whether the beat repeats clearly.

    R waves: peaks of the energy of the 8-25 Hz band at least 0.3 s apart (200 per minute) and taller
    than 0.25 x the typical tall peak, each moved to the largest deflection within 60 ms (0.5 Hz
    high-pass). A piece is clear if at least 80 % of its R-R intervals lie within 20 % of their median."""
    x = filters.notches(ecg, fs, filters.MAINS_HZ)
    band = sosfiltfilt(butter(2, [8, 25], "bandpass", fs=fs, output="sos"), x)
    energy = sosfiltfilt(butter(2, 5, "lowpass", fs=fs, output="sos"), np.minimum(band ** 2, np.percentile(band ** 2, 99)))
    pk, _ = find_peaks(energy, distance=int(0.3 * fs))
    pk, _ = find_peaks(energy, distance=int(0.3 * fs), height=0.25 * np.percentile(energy[pk], 90))
    hp = sosfiltfilt(butter(2, 0.5, "highpass", fs=fs, output="sos"), x)
    w = int(0.06 * fs)
    r = np.array([max(0, k - w) + np.argmax(np.abs(hp[max(0, k - w):k + w])) for k in pk])
    rr, rr_t = np.diff(t[r]), t[r][1:]
    pieces = []
    for start in np.arange(t[0], t[-1] - 15, 30):
        k = (rr_t >= start) & (rr_t < start + 30)
        pieces.append(bool(k.sum() >= 5 and np.mean(np.abs(rr[k] / np.median(rr[k]) - 1) < 0.2) >= 0.8))
    return r, pieces, hp


def human(path):
    rec = load(path)
    t, ecg, tp, fsp = rec["t"], rec["ecg"], rec["tp"], rec["fsp"]
    out = {"file": os.path.basename(path), "duration (s)": round(t[-1] - t[0]),
           "mains at (Hz)": round(float(rec["mains_hz"]), 2),
           "gain (V/V)": rec["settings"].get("ecg_gain", "not recorded"),
           "finger temperature (°C)": round(float(np.mean(rec["temp"])), 1)}
    r, pieces, hp = human_beats(ecg, t)
    out["clear beat (pieces)"] = "%d of %d" % (sum(pieces), len(pieces))
    out["beat"] = sum(pieces) >= 0.5 * len(pieces)
    light = filters.ppg_lowpass(rec["ir"], fsp)
    heart = sosfiltfilt(butter(2, [0.7, 3.0], "bandpass", fs=fsp, output="sos"), light)
    rates, regular = [], []
    for s0 in np.arange(tp[0], tp[-1] - 30 + 1e-6, 30):
        k = (tp >= s0) & (tp < s0 + 30)
        f, p = welch(heart[k], fs=fsp, nperseg=int(10 * fsp), nfft=int(60 * fsp))
        b = (f >= 0.7) & (f <= 3.0)
        rates.append(60 * f[b][np.argmax(p[b])])
        y = heart[k] - np.mean(heart[k])
        alike = np.correlate(y, y, mode="full")[len(y) - 1:] / (len(y) - np.arange(len(y)))
        part = alike[int(fsp / 3):int(1.5 * fsp)] / alike[0]
        tops, _ = find_peaks(part)
        regular.append(bool(len(tops) and part[tops].max() >= 0.5))
    out["optical heart rate (/min)"] = round(float(np.median(rates)), 1)
    out["clear optical pulse (pieces)"] = "%d of %d" % (sum(regular), len(regular))
    out["optical"] = sum(regular) >= 0.5 * len(regular)
    out["light (counts)"] = round(float(np.mean(rec["ir"])))
    if out["beat"]:
        rr = np.diff(t[r])
        med = np.median(rr[(rr > 0.3) & (rr < 1.5)])
        lag, beats = averaged(hp, t, t[r], (-300, 500))
        avg = np.median(beats, axis=0)
        q, tw = (lag >= -60) & (lag <= 60), (lag >= 150) & (lag <= 400)
        out.update({"beats": int(len(r)), "heart rate (/min)": round(60 / med, 1),
                    "QRS (µV)": round(float(np.ptp(avg[q]))), "R peak (µV)": round(float(avg[np.argmin(np.abs(lag))])),
                    "T peak after R (ms)": round(float(lag[tw][np.argmax(avg[tw])]))})
        # optical pulse on the R waves, against averages on random times
        half = int(0.4 * fsp)
        centres = np.searchsorted(tp, t[r])
        pulse = analysis.averaged(heart, centres, half)
        rng = np.random.default_rng(0)
        noise = [np.ptp(analysis.averaged(heart, np.sort(rng.integers(half, len(heart) - half, len(centres))), half))
                 for _ in range(200)]
        out["optical pulse on R (% of light)"] = round(100 * np.ptp(pulse) / np.mean(light), 3)
        out["random 97.5 % (% of light)"] = round(100 * np.percentile(noise, 97.5) / np.mean(light), 3)
        out["optical pulse"] = bool(np.ptp(pulse) > np.percentile(noise, 97.5))
        out["optical minus ECG rate (/min)"] = round(out["optical heart rate (/min)"] - 60 / med, 1)
    return out


def plain(v):
    return v.item() if hasattr(v, "item") else str(v)


if __name__ == "__main__":
    unzip("human_bench")
    res = [human(f) for f in sorted(glob.glob(os.path.join(FOLDER, "h_*.csv")))]
    with open(output("bench_recordings.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=plain)
    for o in res:
        print(json.dumps(o, ensure_ascii=False, default=plain))
