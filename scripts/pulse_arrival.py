"""Pulse arrival time (PAT) and PQ interval in non-overlapping 30 s windows, for the three runs that
went through 1, 2 and 4 % (Table 5.4). Each run on its own, never pooled.

For every 30 s window of every recording:
- ECG: R waves and R times (mpcb), averaged beat (mains fitted out, 3 Hz high-pass, median of the
  beats on their R marks), wave points with sessions.ecg_points, PQ = QRS on - P on.
- PPG: infrared light, 32 Hz low-pass and 1 Hz high-pass (forwards and backwards), turned upside down
  and in % of the light level, so arriving blood goes up (more blood, less light back). Averaged on
  the R times (median), read between samples with a cubic spline every 0.25 ms.
- Upstroke: the steepest rise in the 60 ms before the pulse peak (peak searched from 0 to 150 ms, or
  to 0.9 of the beat interval if shorter). PAT = R to the upstroke + filters.ECG_DELAY_MS, because
  the ECG chip outputs each sample that much after it happened.
- A window counts when it has at least 100 beats, at least half of its 10 s steps are "clean"
  (sessions.vitals), the pulse (peak minus the minimum before the upstroke) is at least 4 x the
  noise left in the average (half the standard deviation of the odd-minus-even difference over one
  beat), and the upstrokes of the odd and of the even beats agree within 3 ms.

Table: per dose, in the order the run went ("after 4 %" once 4 % has been reached), the medians of
the windows that counted, without windows in which the dose changed. A window's PQ is left out when
its R-R is within 1.5 ms of a whole number of mains cycles (as isoflurane/table.py), and PQ is "-"
when no window is left. PAT is "-" when the median pulse
is below WEAK_PCT of the light level: then the upstroke cannot be timed (Mouse 1, run 2 at 4 %,
0.03 % at 50 samples per second, against 0.14 to 0.79 % in every other cell).

    py -3.13 scripts/pulse_arrival.py      prints the windows that counted and the table;
                                            one row per window in outputs/pulse_arrival.csv
"""
import contextlib
import csv
import io
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import filters, sessions  # noqa: E402
from mpcb.recording import Recording, output  # noqa: E402

RUNS = [("22 Oct, 30 g", "Mouse 1, run 1"), ("22 Oct, 25 g", "Mouse 2, run 3"), ("26 Oct, 30 g", "Mouse 1, run 2")]
WIN_S = 30
GRID = np.arange(-50, 200, 0.25)             # ms from R, for the averaged pulse
BEAT_MS = (-100, 60)
WEAK_PCT = 0.05


def pulse_signal(rec):
    """Infrared light, 32 Hz low-pass and 1 Hz high-pass, upside down, in % of the light level."""
    light = filters.ppg_lowpass(rec.ir_nA, rec.fs_ppg)
    hp = sosfiltfilt(butter(2, 1.0, "highpass", fs=rec.fs_ppg, output="sos"), light)
    return -100 * hp / np.mean(light)


def pulse_points(t, y, rr_ms):
    """Upstroke, peak and size of an averaged pulse (ms from R as recorded, % of the light)."""
    d = np.gradient(y, t)
    look = (t >= 0) & (t <= min(150, 0.9 * rr_ms))
    i_peak = np.flatnonzero(look)[np.argmax(y[look])]
    rise = (t >= t[i_peak] - 60) & (t <= t[i_peak]) & (t >= -20)
    i_up = np.flatnonzero(rise)[np.argmax(d[rise])]
    low = (t >= t[i_up] - 60) & (t <= t[i_up])
    i_min = np.flatnonzero(low)[np.argmin(y[low])]
    return {"up": t[i_up], "peak": t[i_peak], "size": y[i_peak] - y[i_min]}


def windows(name, run):
    """One dict per 30 s window of the run."""
    v = sessions.vitals(name)
    first = sessions.started(sessions.files(name)[0])
    rows = []
    for f in sessions.files(name):
        with contextlib.redirect_stdout(io.StringIO()):
            rec = Recording(f)
            r = rec.r_waves()
        if not rec.has_ppg:
            continue
        offset = (sessions.started(f) - first).total_seconds()
        fs = rec.fs_ecg
        r_t = rec.r_times(r)
        ok = ~np.isnan(r_t)
        r, r_t = r[ok], r_t[ok]
        ecg = filters.ecg_highpass(filters.mains_fitted_out(rec.ecg, fs), fs)
        spline = CubicSpline(rec.t_ppg, pulse_signal(rec))
        half = (int(-BEAT_MS[0] * fs / 1000), int(BEAT_MS[1] * fs / 1000))
        t_beat = 1000 * np.arange(-half[0], half[1]) / fs
        end = min(rec.t_ecg[-1], rec.t_ppg[-1])
        for s in np.arange(0, end - WIN_S + 1e-9, WIN_S):
            inw = (r_t >= s + 0.25) & (r_t < s + WIN_S - 0.25)
            mid = offset + s + WIN_S / 2
            steps = np.abs(v["t"] - mid) < WIN_S / 2
            row = {"run": run, "file": os.path.basename(f), "start_s": round(offset + s, 1),
                   "dose": sessions.dose_at(v["changes"], mid),
                   "dose_change": any(offset + s < c < offset + s + WIN_S for c, _ in v["changes"]),
                   "beats": int(inw.sum()), "clean": bool(steps.any() and np.mean(v["clean"][steps]) >= 0.5),
                   "used": False}
            if inw.sum() < 100:
                rows.append(row)
                continue
            rr_ms = 1000 * np.median(np.diff(r_t[inw]))
            ks = r[inw]
            ks = ks[(ks - half[0] >= 0) & (ks + half[1] <= len(ecg))]
            beat = np.median([ecg[k - half[0]:k + half[1]] for k in ks], axis=0)
            try:
                pts = sessions.ecg_points(t_beat, beat)
            except (ValueError, IndexError):
                pts = None
            pieces = np.array([spline(x + GRID / 1000) for x in r_t[inw]])
            odd_avg, even_avg = np.median(pieces[0::2], axis=0), np.median(pieces[1::2], axis=0)
            pp = pulse_points(GRID, np.median(pieces, axis=0), rr_ms)
            agree = abs(pulse_points(GRID, odd_avg, rr_ms)["up"] - pulse_points(GRID, even_avg, rr_ms)["up"])
            one = (GRID >= 0) & (GRID < rr_ms)
            noise = np.std((odd_avg - even_avg)[one]) / 2
            row.update({"hr": round(60000 / rr_ms, 1), "rr_ms": round(rr_ms, 1),
                        "pq_ms": round(pts["QRS on"] - pts["P on"], 1) if pts else np.nan,
                        "pat_ms": round(pp["up"] + filters.ECG_DELAY_MS, 1),
                        "pulse_pct": round(pp["size"], 4), "pulse_to_noise": round(pp["size"] / noise, 1),
                        "odd_even_ms": round(agree, 1),
                        "used": row["clean"] and agree <= 3.0 and pp["size"] >= 4 * noise})
            rows.append(row)
    return rows


def locked(rr_ms):
    """R-R within 1.5 ms of a whole number of mains cycles (20 ms): the mains left in the ECG then
    falls at the same point of every beat and does not average away from the P wave."""
    return abs(rr_ms - 20 * round(rr_ms / 20)) <= 1.5


def table(rows):
    """[(dose label, n, PAT, PQ, heart rate)] per dose, in the order the run went."""
    order, seen4 = [], False
    for x in rows:
        if np.isnan(x["dose"]):
            continue
        x["label"] = "%g %%" % x["dose"] + (" after 4 %" if seen4 and x["dose"] != 4 else "")
        seen4 = seen4 or x["dose"] == 4
        if x["label"] not in order:
            order.append(x["label"])
    out = []
    for lab in order:
        at = [x for x in rows if x.get("label") == lab and x["used"] and not x["dose_change"]]
        if not at:
            continue
        pq = [x["pq_ms"] for x in at if np.isfinite(x["pq_ms"]) and not locked(x["rr_ms"])]
        weak = np.median([x["pulse_pct"] for x in at]) < WEAK_PCT
        out.append((lab, len(at), "-" if weak else "%.1f" % np.median([x["pat_ms"] for x in at]),
                    "-" if not pq else "%.1f" % np.median(pq), "%.0f" % np.median([x["hr"] for x in at])))
    return out


if __name__ == "__main__":
    everything = []
    for name, run in RUNS:
        rows = windows(name, run)
        everything += rows
        print("%s (%s): %d of %d windows counted" % (run, name, sum(x["used"] for x in rows), len(rows)))
        for lab, n, pat, pq, hr in table(rows):
            print("   %-16s n = %-3d pulse arrival %5s ms   PQ %5s ms   heart rate %s /min" % (lab, n, pat, pq, hr))
    keys = ["run", "file", "start_s", "dose", "dose_change", "beats", "clean", "used", "hr", "rr_ms", "pq_ms",
            "pat_ms", "pulse_pct", "pulse_to_noise", "odd_even_ms"]
    with open(output("pulse_arrival.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for x in everything:
            w.writerow({k: x.get(k, "") for k in keys})
