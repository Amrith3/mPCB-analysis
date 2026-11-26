"""Development recordings, July to September 2026: six bench recordings on human skin and six murine
recordings, one for each electrode type and placement that was tried. They are analysed with the same
functions as the isoflurane recordings (mpcb.analysis), with the same definitions:

- clear beat: 30 s pieces in which the beat repeats clearly (analysis.r_waves)
- mains: share of the ECG power above 3 Hz within 1 Hz of 50 Hz and its harmonics (as scripts/quality.py)
- clipped: ECG samples at the end of the chip's range (as Recording.clipped)
- range used: 99.9th percentile of the ECG counts in % of the chip's range (131071 counts)
- heart rate: 60 / median R-R interval, R times read between samples (analysis.r_times)
- QRS: highest minus lowest point of the averaged beat from -15 to +25 ms around R (beats lined up on
  their R times on a 0.25 ms grid, median), after the mains notches and the 3 Hz high-pass
- SNR: analysis.snr_db per 30 s piece with a clear beat, median (as Recording.beat_quality), but with
  all mains harmonics notched (filters.MAINS_HZ), because in these recordings the mains at 100, 200 and
  250 Hz is not small as it is in the isoflurane recordings
- samples lost without a gap (firmware of early September): the mains then shows above 50 Hz
  (Recording.mains_hz) and the times are stretched by mains / 50, so the rates are not 1.1 % high
- SDNN, RMSSD: analysis.hrv over the whole recording

The murine detector searches beat intervals of 80-300 ms only, so the human recordings get human
settings: R waves from the 8-25 Hz band (as the live detector), QRS from -60 to +60 ms, optical heart
band 0.7-3 Hz. A 30 s piece has a clear beat if at least 80 % of its R-R intervals lie within 20 % of
their median, and a clear optical pulse if the heart band repeats clearly at 0.33-1.5 s (as
analysis.breathing_rate).

Three of the files have no settings line (they are older than it), so this script reads the CSV itself
instead of with mpcb.recording.Recording; the values are the same.

    python early/early_recordings.py DATA_FOLDER      prints every value, writes outputs/early/early_results.json
"""
import contextlib
import glob
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters  # noqa: E402
from mpcb.recording import output  # noqa: E402

FS = 512.0
FULL_SCALE = 131071
# murine file -> (placement, electrodes)
MURINE = {
    "m_0709_162855.csv": ("sides of the chest", "copper tape"),
    "m_0819_154122.csv": ("sides of the chest", "gelled Ag/AgCl"),
    "m_0820_150938.csv": ("Lead II", "gelled Ag/AgCl"),
    "m_0827_134007.csv": ("Lead II", "gelled Ag/AgCl"),
    "m_0918_100836.csv": ("forepaws, Lead I", "copper plates"),
    "m_0918_101859.csv": ("forepaws, Lead I", "gelled Ag/AgCl"),
}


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


def mains_share(x, fs=FS):
    """Share (%) of the ECG power above 3 Hz within 1 Hz of 50 Hz and its harmonics (scripts/quality.py)."""
    y = filters.ecg_highpass(x, fs)
    f, p = welch(y, fs=fs, nperseg=min(len(y), int(8 * fs)))
    mains = sum(p[np.abs(f - f0) <= 1].sum() for f0 in filters.notch_frequencies(fs, filters.MAINS_HZ))
    return 100 * mains / p[f >= filters.ECG_HP_HZ].sum()


def averaged(x, t, times, ms):
    """Each beat of x around the times, read between samples on a 0.25 ms grid from ms[0] to ms[1]."""
    lag = np.arange(ms[0], ms[1] + 0.125, 0.25)
    ok = (times + lag[0] / 1000 > t[0]) & (times + lag[-1] / 1000 < t[-1])
    beats = CubicSpline(t, x)(times[ok, None] + lag / 1000)
    return lag, beats


def murine(path):
    rec = load(path)
    t, ecg = rec["t"], rec["ecg"]
    out = {"file": os.path.basename(path), "duration (s)": round(t[-1] - t[0]),
           "gain (V/V)": rec["settings"].get("ecg_gain", "not recorded"),
           "range used (%)": round(100 * np.percentile(np.abs(rec["raw"]), 99.9) / FULL_SCALE, 1),
           "clipped (%)": round(100 * np.mean(np.abs(rec["raw"]) >= 0.99 * FULL_SCALE), 2),
           "mains (%)": round(mains_share(ecg), 1),
           "skin temperature (°C)": round(float(np.mean(rec["temp"])), 1)}
    pieces = []
    with contextlib.redirect_stdout(io.StringIO()):
        r = analysis.r_waves(ecg, FS, pieces)
    n_clear = sum(c for _, _, c in pieces)
    out["clear beat (pieces)"] = "%d of %d" % (n_clear, len(pieces))
    out["beat"] = n_clear >= 0.5 * len(pieces)
    if out["beat"]:
        rt = analysis.r_times(ecg, t, FS, r)
        keep = ~np.isnan(rt)
        r, rt = r[keep], rt[keep]
        rr = np.diff(rt)
        med = np.median(rr)
        x = filters.ecg_highpass(filters.notches(ecg, FS, filters.MAINS_HZ), FS)
        lag, beats = averaged(x, t, rt, (-40, 40))
        qrs = (lag >= -15) & (lag <= 25)
        snr = []
        for first, end, clear in pieces:
            inside = (r >= first) & (r < end)
            if clear and inside.sum() >= 10:
                snr.append(analysis.snr_db(t, x, rt[inside], np.median(np.diff(rt[inside]))))
        sdnn, rmssd = analysis.hrv(rr, FS)
        normal = np.abs(rr / med - 1) < 0.4
        out.update({"beats": int(len(rt)), "heart rate (/min)": round(60 / med, 1),
                    "R-R 2-98 % (ms)": [round(v) for v in np.percentile(1000 * rr[normal], [2, 98])],
                    "QRS (µV)": round(float(np.ptp(np.median(beats, axis=0)[qrs]))),
                    "SNR (dB)": round(float(np.median(snr)), 1), "SDNN (ms)": round(sdnn, 2), "RMSSD (ms)": round(rmssd, 2)})
        # is every marked beat a heartbeat? odd and even beats, and a spectral line at half the rate
        odd, even = np.median(beats[0::2], axis=0), np.median(beats[1::2], axis=0)
        f, p = welch(x, fs=FS, nperseg=int(16 * FS))
        floor = np.median(p[(f > 0.5) & (f < 30)])
        line = [float(p[np.abs(f - k / med) <= 0.1].max() / floor) for k in (1, 0.5)]
        out.update({"odd/even beat correlation": round(float(np.corrcoef(odd, even)[0, 1]), 4),
                    "odd/even QRS (µV)": [round(float(np.ptp(odd[qrs]))), round(float(np.ptp(even[qrs])))],
                    "spectral line at rate, at half rate (x floor)": [round(v, 1) for v in line]})
        hw = rec["rtor"][rec["rtor"] > 0]                   # one value per beat the chip detected
        out.update({"chip detector intervals": int(len(hw)),
                    "chip detector median (/min)": round(60000 / np.median(hw), 1) if len(hw) else None,
                    "chip detector range (ms)": [round(float(hw.min())), round(float(hw.max()))] if len(hw) else None,
                    "chip detector within 5 % (%)": round(100 * np.mean(np.abs(60000 / hw / (60 / med) - 1) <= 0.05)) if len(hw) else None,
                    "live heart rate median (/min)": round(float(np.nanmedian(rec["live_hr"])), 1) if np.any(~np.isnan(rec["live_hr"])) else None})
        # the live trace stored in the file (0.5 Hz high-pass, 100 Hz low-pass, comb, past samples only)
        # against the raw signal filtered afterwards with the notches and the same 0.5 Hz high-pass
        ref = sosfiltfilt(butter(2, 0.5, "highpass", fs=FS, output="sos"), filters.notches(ecg, FS, filters.MAINS_HZ))
        lag_l, ref_b = averaged(ref, t, rt, (-40, 40))
        _, live_b = averaged(np.nan_to_num(rec["live_ecg"]), t, rt, (-40, 40))
        ref_m, live_m = np.median(ref_b, axis=0), np.median(live_b, axis=0)
        out["live trace: QRS change (%)"] = round(100 * (np.ptp(live_m[qrs]) / np.ptp(ref_m[qrs]) - 1))
        out["live trace: R later by (ms)"] = round(float(lag_l[np.argmax(live_m)] - lag_l[np.argmax(ref_m)]), 2)
        # beats locked to the mains period would have intervals of whole 20 ms cycles
        out["R-R in mains cycles"] = round(1000 * med / 20, 2)
    # breathing in the optical signal (counts; the oldest files have no light range)
    if np.median(rec["ir"]) > 5000:
        band = filters.breathing_band(filters.ppg_lowpass(rec["ir"], rec["fsp"]), rec["fsp"])
        n = int(30 * rec["fsp"])
        rates = np.array([analysis.breathing_rate(band[i:i + n], rec["fsp"]) for i in range(0, len(band) - n + 1, n)])
        if np.sum(~np.isnan(rates)) >= 0.5 * len(rates):
            out["breathing (/min)"] = round(float(np.nanmedian(rates)), 1)
            out["breathing pieces"] = "%d of %d" % (np.sum(~np.isnan(rates)), len(rates))
    for tn, note in rec["notes"]:
        if "heat" in note.lower():
            k = int(np.searchsorted(t, tn))
            out["heating on after (s)"] = round(tn - t[0])
            out["mains before, after heating on (%)"] = [round(mains_share(ecg[:k]), 1), round(mains_share(ecg[k:]), 1)]
    out["placement"], out["electrodes"] = MURINE[out["file"]]
    return out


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
    folder = sys.argv[1]
    res = {"human": [human(f) for f in sorted(glob.glob(os.path.join(folder, "h_*.csv")))],
           "murine": [murine(f) for f in sorted(glob.glob(os.path.join(folder, "m_*.csv")))]}
    with open(output("early", "early_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=plain)
    for group in ("human", "murine"):
        print("=====", group)
        for o in res[group]:
            print(json.dumps(o, ensure_ascii=False, default=plain))
