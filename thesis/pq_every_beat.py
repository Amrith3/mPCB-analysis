"""The PQ interval of every single beat of Mouse 1, run 2 (used by fig_pq_and_rj.py).

No averaging: each beat is measured on its own with the slope rule of Merentie et al. (2015) (sessions.ecg_points).
Beats where the P wave cannot be measured are left out by rules that look only at the rhythm, the size and shape
of the P wave and the noise, never at the PQ value. measure() takes about 2 minutes.
"""
import contextlib
import io
import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, sessions  # noqa: E402
from mpcb.recording import Recording  # noqa: E402

SESSION = "26 Oct, 30 g"           # 1 % 0-5.3 min, 2 % 5.3-10.6, 4 % 10.6-16.0, 0 % 16.0-29.3


def local(x, half=60):
    """Median of the 121 beats around each beat (about 15-20 s): the usual value at that moment."""
    return np.array([np.median(x[max(0, i - half):i + half + 1]) for i in range(len(x))])


def exponential(x, end_value, size, tau):
    """Starts at end_value + size and approaches end_value; tau is the time constant."""
    return end_value + size * np.exp(-x / tau)


def measure(session=SESSION):
    """Every beat of the session: its numbers, the rules and which beats are kept (see the steps below)."""
    # 1. every beat of the session, measured on its own -------------------------------------------------------------
    first = sessions.started(sessions.files(session)[0])
    rows = []           # one row per beat
    for f in sessions.files(session):
        with contextlib.redirect_stdout(io.StringIO()):
            rec = Recording(f)
            r = analysis.r_waves(rec.ecg, rec.fs_ecg)                    # R marks, as for the heart rate
        fs = rec.fs_ecg
        offset = (sessions.started(f) - first).total_seconds()
        ecg = filters.ecg_highpass(filters.mains_fitted_out(rec.ecg, fs), fs)   # cleaned as in isoflurane/table.py
        fast = sosfiltfilt(butter(4, 60, btype="high", fs=fs, output="sos"), ecg)  # noise above 60 Hz (not P wave)
        rt = analysis.r_times(rec.ecg, rec.t_ecg, fs, r)                 # exact R time of each beat, between samples
        for j in range(1, len(r) - 1):
            if np.isnan(rt[j - 1:j + 2]).any():
                continue
            rr, rr_next = 1000 * (rt[j] - rt[j - 1]), 1000 * (rt[j + 1] - rt[j])   # ms to the previous and next beat
            start = max(-100, -rr + 60)                                  # begin 60 ms after the previous R (its J wave)
            k0, k1 = r[j] + int(start * fs / 1000) - 1, r[j] + int(0.060 * fs)
            if rr < 80 or k0 < 0 or k1 > len(ecg):
                continue
            t_ms = 1000 * (rec.t_ecg[k0:k1] - rt[j])                      # time from this beat's R
            try:
                p = sessions.ecg_points(t_ms, ecg[k0:k1])                # the slope rule of ecg_points on this one beat
            except ValueError:
                continue
            rows.append((offset + rt[j], rr, rr_next, p["QRS on"] - p["P on"], p["P"][1], p["P"][0], p["P on"],
                         p["P off"], p["P on"] <= t_ms[0] + 1, np.sqrt(np.mean(fast[k0:k1][t_ms < -10] ** 2)),
                         p["R"][1], p["S"][1], p["J"][1]))
    t, rr, rr_next, pq, p_size, p_peak, p_on, p_off, at_edge, noise, r_amp, s_amp, j_amp = np.array(rows, float).T
    t = t / 60                                                           # minutes

    # 2. which beats can be measured: rules on the rhythm, the P wave and the noise, never on PQ ----------------------
    usual_rr, usual_p = local(rr), local(p_size)
    v = sessions.vitals(session)                                       # 10 s windows marked clean, as for the heart rate
    window = np.clip(np.searchsorted(v["t"], 60 * t), 1, len(v["t"]) - 1)
    window -= np.abs(v["t"][window - 1] - 60 * t) < np.abs(v["t"][window] - 60 * t)   # the nearest window centre
    noisy_window = (np.abs(v["t"][window] - 60 * t) <= 5) & ~v["clean"][window]
    rules = [
        ("in a noisy 10 s window (noise > 3x or mains > 5x the usual, as for the heart rate)", noisy_window),
        ("P start not found (the rule ran to the start of the piece)", at_edge == 1),
        ("irregular rhythm (interval before or after > 20 % from the usual)",
         (np.abs(rr / usual_rr - 1) > 0.2) | (np.abs(rr_next / usual_rr - 1) > 0.2)),
        ("no P wave (smaller than half the usual P)", p_size < 0.5 * usual_p),
        ("a spike, not a P wave (more than twice the usual P)", p_size > 2 * usual_p),
        ("a spike, not a P wave (narrower than 8 ms)", p_off - p_on < 8),
        ("P start more than 15 ms before the P peak (longer than a P wave)", p_peak - p_on > 15),
        ("too noisy (noise above 60 Hz more than 1/4 of the P size)", p_size < 4 * noise),
    ]
    out = np.zeros(len(t), bool)
    for name, rule in rules:
        print("%-68s %5.1f %% of beats, %4d not already left out" % (name, 100 * rule.mean(), np.sum(rule & ~out)))
        out |= rule
    keep = ~out
    print("measured %d of %d beats (%.1f %%)" % (keep.sum(), len(t), 100 * keep.mean()))

    return dict(t=t, rr=rr, rr_next=rr_next, pq=pq, p_size=p_size, p_peak=p_peak, p_on=p_on, p_off=p_off,
                noise=noise, usual_rr=usual_rr, usual_p=usual_p, rules=rules, keep=keep,
                r_amp=r_amp, s_amp=s_amp, j_amp=j_amp)              # R, S, J sizes from the baseline (µV)
