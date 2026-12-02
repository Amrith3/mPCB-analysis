"""Numbers of Sections 5.3, 5.5 and 5.6 that come from no figure or table.

- PPG clock: how much faster than its setting the PPG ran, per recording (Section 5.3).
- R marks on the J wave: at 4 %, the share of the detector's marks (r_waves) that lie on J, more than
  5 ms after the R time found by matching each beat to the averaged beat (r_times), and the RMSSD and
  heart rate from the marks against those from the R times (Section 5.3).
- Breathing: the autocorrelation rate (sessions.vitals) against the strongest Welch frequency of the
  same 30 s of breathing band, share within 10 % per run (Section 5.3).
- The ECG chip's own beat detector (rtor_ms): its rate in each 10 s step, 60000 / median of its R-R
  intervals, against the software rate; beats it missed; and, where the two differ by more than 5 %
  and the PPG heart rate is within 5 % of one of them, which one the PPG supports (Section 5.5).
- Optical pulse, in the recordings at 200 samples per second: the share of the infrared pulse's power
  above 50 Hz (light with a 1 Hz high-pass averaged on the R times over one beat, power of its
  harmonics up to the Nyquist frequency), and the infrared and green pulse of the heart band averaged
  on the R times, the green one against the 97.5th percentile of 200 averages on random times
  (Section 5.5).
- Breathing range in the reference recording (Section 5.5) and the heart rate over the 1 % stretch
  of Mouse 1, run 2 (Section 5.6).

    py -3.13 scripts/text_numbers.py      prints them (takes a few minutes)
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, sessions  # noqa: E402
from mpcb.recording import FILE, Recording  # noqa: E402

RUNS = {"8 Oct": "Mouse 2, run 1", "20 Oct": "Mouse 2, run 2", "22 Oct, 25 g": "Mouse 2, run 3",
        "22 Oct, 30 g": "Mouse 1, run 1", "26 Oct, 30 g": "Mouse 1, run 2"}


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


def green(f):
    """The green light of a recording's PPG rows (counts)."""
    d = pd.read_csv(f, comment="#", low_memory=False, usecols=["ir", "green"])
    return d.loc[d["ir"].notna(), "green"].to_numpy(float)


def offset(name, f):
    return (sessions.started(f) - sessions.started(sessions.files(name)[0])).total_seconds()


print("PPG clock (% faster than the setting):")
for name in RUNS:
    for f in sessions.files(name):
        rec = quiet(Recording, f)
        if rec.has_ppg and rec.t_ecg[-1] > 60:
            written = float(rec.settings["ppg_sr"].rstrip("sp"))
            print("   %s  %g per second  %.3f %%" % (os.path.basename(f), written, 100 * (rec.fs_ppg / written - 1)))

print("\nR marks of the detector (r_waves) in the last 2 min at 4 %, against the R times (r_times):")
for name in ["22 Oct, 30 g", "22 Oct, 25 g", "26 Oct, 30 g"]:
    v = sessions.vitals(name)
    level, start, end = next(e for e in sessions.epochs(v) if e[0] == 4)
    for f in sessions.files(name):
        rec = quiet(Recording, f)
        off, fs = offset(name, f), rec.fs_ecg
        r = quiet(rec.r_waves)
        r_t = rec.r_times(r)
        keep = ~np.isnan(r_t) & (r_t + off >= max(start, end - 120)) & (r_t + off < end)
        if keep.sum() < 100:
            continue
        mark, true = rec.t_ecg[r[keep]], r_t[keep]
        late = 1000 * (mark - true)
        on_j = late > 5
        pieces = np.floor((true - true[0]) / 30)
        rmssd = [[analysis.hrv(np.diff(x[pieces == p]), fs)[1] for p in np.unique(pieces)] for x in (mark, true)]
        print("   %s %s: %d beats, %.0f %% of the marks on J%s; RMSSD (median of 30 s) %.2f ms from the marks, "
              "%.2f ms from the R times; heart rate %.1f and %.1f per minute"
              % (RUNS[name], os.path.basename(f), keep.sum(), 100 * on_j.mean(),
                 ", %.1f-%.1f ms late (5-95 %%)" % tuple(np.percentile(late[on_j], [5, 95])) if on_j.sum() > 10 else "",
                 np.nanmedian(rmssd[0]), np.nanmedian(rmssd[1]), 60 / np.mean(np.diff(mark)), 60 / np.mean(np.diff(true))))

print("\nBreathing: autocorrelation against the strongest Welch frequency, within 10 %:")
for name in ["20 Oct", "22 Oct, 25 g", "22 Oct, 30 g", "26 Oct, 30 g"]:
    v = sessions.vitals(name)
    same = n = 0
    for f in sessions.files(name):
        rec = quiet(Recording, f)
        if not rec.has_ppg:
            continue
        band, fp, tp, off = rec.breathing_band(), rec.fs_ppg, rec.t_ppg, offset(name, f)
        for when, rate in zip(v["t"], v["breathing"]):
            mid = when - off
            if not np.isfinite(rate) or mid < 15 or mid + 15 > tp[-1]:
                continue
            near = (tp >= mid - 15) & (tp < mid + 15)
            fr, p = welch(band[near], fs=fp, nperseg=int(near.sum()), nfft=int(120 * fp))
            inside = (fr >= filters.BREATH_HZ[0]) & (fr <= filters.BREATH_HZ[1])
            same += abs(60 * fr[inside][np.argmax(p[inside])] / rate - 1) <= 0.1
            n += 1
    print("   %s: %d of %d steps (%.0f %%)" % (RUNS[name], same, n, 100 * same / n))

print("\nECG chip's beat detector against the software heart rate (10 s steps with a software rate):")
sides = decided = 0
for name, run in RUNS.items():
    v = sessions.vitals(name)
    agree = n = 0
    missed, per_window = [], []
    for f in sessions.files(name):
        off = offset(name, f)
        d = pd.read_csv(f, comment="#", low_memory=False, usecols=["sample_type", "time_s", "rtor_ms"])
        e = d[d["sample_type"] == "ECG"]
        t, rtor = e["time_s"].to_numpy(), e["rtor_ms"].to_numpy()
        chip_t, chip_rr = t[rtor > 0], rtor[rtor > 0]
        rec = quiet(Recording, f)
        soft_t = rec.t_ecg[quiet(rec.r_waves)]
        for k in np.flatnonzero((v["t"] >= off) & (v["t"] < off + t[-1]) & np.isfinite(v["hr"])):
            s = v["t"][k] - off - sessions.STEP_S / 2
            inw = (chip_t >= s) & (chip_t < s + sessions.STEP_S)
            rr = chip_rr[inw & (chip_rr >= 80) & (chip_rr <= 300)]
            chip = 60000 / np.median(rr) if len(rr) else np.nan
            hr, ppg = v["hr"][k], v["ppg_hr"][k]
            ok = abs(chip / hr - 1) <= 0.05
            n += 1
            agree += ok
            beats = np.sum((soft_t >= s) & (soft_t < s + sessions.STEP_S))
            per_window.append(beats)
            if not ok:
                missed.append(beats - inw.sum())
                if np.isfinite(ppg) and (abs(ppg / hr - 1) <= 0.05 or abs(ppg / chip - 1) <= 0.05):
                    decided += 1
                    sides += abs(ppg / hr - 1) <= 0.05
    print("   %s: within 5 %% in %d of %d steps (%.0f %%); where not, it missed a median of %s of %.0f beats"
          % (run, agree, n, 100 * agree / n, "%.0f" % np.median(missed) if missed else "-", np.median(per_window)))
print("   where the two differ and the PPG heart rate is within 5 %% of one: the PPG sides with the software in %d of %d"
      % (sides, decided))

print("\nOptical pulse on the R times (recordings at 200 samples per second with at least 1000 beats):")
for name in ["20 Oct", "22 Oct, 25 g", "22 Oct, 30 g"]:
    for f in sessions.files(name):
        rec = quiet(Recording, f)
        if not rec.has_ppg:
            continue
        r_t = rec.r_times(quiet(rec.r_waves))
        r_t = r_t[~np.isnan(r_t)]
        if len(r_t) < 1000:
            continue
        period = np.median(np.diff(r_t))
        r_t = r_t[(r_t > rec.t_ppg[0] + 0.05) & (r_t + max(period, 0.15) < rec.t_ppg[-1])]
        # infrared with a 1 Hz high-pass, averaged over one beat on a 0.5 ms grid: power of its harmonics
        light = sosfiltfilt(butter(2, 1.0, "highpass", fs=rec.fs_ppg, output="sos"), rec.ir_nA)
        pulse = np.median(CubicSpline(rec.t_ppg, light)(r_t[:, None] + np.arange(0, period, 0.0005)), axis=0)
        power = np.abs(np.fft.rfft(pulse))[1:] ** 2
        hz = np.arange(1, len(power) + 1) / period
        below = hz < rec.fs_ppg / 2                                  # up to the Nyquist frequency
        share = 100 * power[below & (hz > 50)].sum() / power[below].sum()
        # heart band averaged on the R times (as sessions.dose_averages); green against 200 averages on random times
        beat = np.arange(-0.05, 0.15, 0.002)
        sizes = []
        for light in (rec.ir_nA, green(f)):
            heart = CubicSpline(rec.t_ppg, filters.heart_band(filters.ppg_lowpass(light, rec.fs_ppg), rec.fs_ppg))
            sizes.append(100 * np.ptp(np.median(heart(r_t[:, None] + beat), axis=0)) / np.mean(light))
        rng = np.random.default_rng(0)
        chance = np.percentile([100 * np.ptp(np.median(heart(rng.uniform(r_t[0], r_t[-1], len(r_t))[:, None] + beat),
                                                       axis=0)) / np.mean(light) for _ in range(200)], 97.5)
        print("   %s: %.3f %% of the infrared pulse power above 50 Hz; pulse in %% of the light: infrared %.3f, "
              "green %.3f (random 97.5 %%: %.3f, %s)" % (os.path.basename(f), share, *sizes, chance,
                                                        "pulse" if sizes[1] > chance else "no pulse"))

v = sessions.vitals("22 Oct, 30 g")
off = offset("22 Oct, 30 g", FILE)
ref = (v["t"] >= off) & (v["t"] < off + quiet(Recording, FILE).t_ecg[-1])
print("\nReference recording: breathing %.1f to %.1f per minute" % (np.nanmin(v["breathing"][ref]), np.nanmax(v["breathing"][ref])))
v = sessions.vitals("26 Oct, 30 g")
level, start, end = sessions.epochs(v)[0]
at1 = (v["t"] >= start) & (v["t"] < end)
print("Mouse 1, run 2, the whole stretch at %g %%: heart rate %.1f ± %.1f per minute (mean ± SD of the 10 s values)"
      % (level, np.nanmean(v["hr"][at1]), np.nanstd(v["hr"][at1], ddof=1)))
