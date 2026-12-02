"""Thesis figure (Mouse 1, run 2): every beat over the run, with averaged beats underneath.

PQ interval of every beat, with an averaged beat in six 30 s windows (the first 30 s, the last 30 s at 2 %,
      the 30 s around the change from 4 to 0 %, and 30 s around 5, 20 and 25 min).
(R - S)/(J - S) of every beat, with an averaged beat every 5 min and R, S and J marked: R - S is the height
      of R above the S trough, J - S the height of J above it; above 1 R is taller than J.
Single beats: pq_every_beat.measure(). Averaged beats: shifted to match the first window's QRS, median,
sessions.ecg_points; for R, S and J each beat is read at its exact R time before the median. Drawn with a 0.5 ms
Gaussian (display only; all values from the unsmoothed average).

    py -3.13 thesis/fig_pq_and_rj.py      saves outputs/thesis/pq_every_beat.png and r_vs_j.png (and .pdf)
"""
import contextlib
import io
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, sessions  # noqa: E402
from mpcb.recording import Recording, output  # noqa: E402
from pq_every_beat import SESSION, exponential, measure  # noqa: E402

INK, INK_2, GREY, LIGHT = "#1d1d1b", "#5f5e5a", "#a3a097", "#e7e5de"
DOTS, BLUE, ORANGE, GREEN = "#7f7d76", "#2a6fbb", "#de6b35", "#2f8f63"
DOSE_COLOUR = {0: "#f3f1eb", 1: "#dedbd1", 2: "#c1bdb0", 4: "#8c8778"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": False, "savefig.dpi": 300, "pdf.fonttype": 42})

v = sessions.vitals(SESSION)
steps = sessions.epochs(v)
change = dict((level, when) for when, level in v["changes"][::-1])   # first note setting each dose, s
END = 1763.88                                                        # last ECG sample of the session, s
FOUR = [("A", change[1], change[1] + 30), ("B", change[4] - 30, change[4]),
        ("C", change[0] - 15, change[0] + 15), ("D", END - 30, END)]
FIVE = [("A", change[1], change[1] + 30)] + [(c, 60 * k - 15, 60 * k + 15) for c, k in zip("BCDEF", (5, 10, 15, 20, 25))]
MINUTE = [("m0", change[1], change[1] + 30)] + [("m%d" % k, 60 * k - 15, 60 * k + 15) for k in range(1, 30)]
# the 5-min PQ figure with C and D on the dose changes, as in Figure 6: C the last 30 s at 2 % (ending at the change
# to 4 %), D the 30 s around the change from 4 % to 0 %
FIVE_PQ = FIVE[:2] + [("C", change[4] - 30, change[4]), ("D", change[0] - 15, change[0] + 15)] + FIVE[4:]

# averaged beats ----------------------------------------------------------------------------------------------------
first = sessions.started(sessions.files(SESSION)[0])
windows = FOUR + FIVE + FIVE_PQ + MINUTE
pieces, whens = [[] for _ in windows], [[] for _ in windows]
exact_files = []                                                     # per file: offset, spline of the ECG, exact R times
for f in sessions.files(SESSION):
    with contextlib.redirect_stdout(io.StringIO()):
        rec = Recording(f)
        r = analysis.r_waves(rec.ecg, rec.fs_ecg)
    fs = rec.fs_ecg
    offset = (sessions.started(f) - first).total_seconds()
    ecg = filters.ecg_highpass(filters.mains_fitted_out(rec.ecg, fs), fs)
    m = int(0.012 * fs)                                              # room to shift by up to 12 ms
    a, b = int(-0.100 * fs) - m, int(0.060 * fs) + m
    exact_files.append((offset, CubicSpline(rec.t_ecg, ecg), analysis.r_times(rec.ecg, rec.t_ecg, fs, r)))
    for k in r[:-1]:
        when = offset + rec.t_ecg[k]
        for i, (_, lo, hi) in enumerate(windows):
            if lo <= when < hi and k + a >= 0 and k + b <= len(ecg):
                pieces[i].append(ecg[k + a:k + b])
                whens[i].append(when)
t_ecg = 1000 * np.arange(a + m, b - m) / fs
qrs = (t_ecg >= -20) & (t_ecg <= 30)
template = np.median(pieces[0], axis=0)[m:-m][qrs]                  # first 30 s at 1 %, as in Figure 6
tq = np.arange(t_ecg[0], t_ecg[-1], 1000 / 8192)


def averaged(beats):
    lined = []
    for piece in beats:
        match = [np.dot(piece[m + s:len(piece) - m + s][qrs], template) for s in range(-m, m + 1)]
        s = int(np.argmax(match)) - m
        lined.append(piece[m + s:len(piece) - m + s])
    beat = np.median(lined, axis=0)
    p = sessions.ecg_points(t_ecg, beat)
    return p, (gaussian_filter1d(CubicSpline(t_ecg, beat)(tq), 0.5 * 8192 / 1000) - p["base"]) / 1000


def ratio_of(p):
    return (p["R"][1] - p["S"][1]) / (p["J"][1] - p["S"][1])


EXACT_MS = np.arange(-100, 60, 0.1)


def averaged_exact(lo, hi):
    """Median of the beats in lo-hi s, each read at its own exact R time (r_times) on a 0.1 ms grid. Sharp peaks
    keep their height, so R - S and J - S agree with the single beats (whole-sample alignment blunts them ~5 %)."""
    rows = [spline(rt[k] + EXACT_MS / 1000) for offset, spline, rt in exact_files
            for k in np.flatnonzero((offset + rt >= lo) & (offset + rt < hi) & ~np.isnan(rt))]
    beat = np.median(rows, axis=0)
    p = sessions.ecg_points(EXACT_MS, beat)
    return p, (gaussian_filter1d(beat, 0.5 / 0.1) - p["base"]) / 1000


avg = [averaged(x) for x in pieces]
avg_exact = {w: averaged_exact(w[1], w[2]) for w in FIVE}            # for the R, S and J panels
for (letter, lo, hi), (p, _), when in zip(windows[:10], avg, whens):
    print("%s %6.2f-%6.2f min: %3d beats, PQ %.1f ms, R %4.0f, S %5.0f, J %4.0f µV, (R-S)/(J-S) %.2f" % (
        letter, min(when) / 60, max(when) / 60, len(when), p["QRS on"] - p["P on"], p["R"][1], p["S"][1], p["J"][1],
        ratio_of(p)))

# single beats -------------------------------------------------------------------------------------------------------
mm = measure()
rules = dict(mm["rules"])
noisy = next(x for k, x in rules.items() if k.startswith("in a noisy"))
irregular = next(x for k, x in rules.items() if k.startswith("irregular rhythm"))
ratio = (mm["r_amp"] - mm["s_amp"]) / (mm["j_amp"] - mm["s_amp"])
keep_ratio = ~noisy & ~irregular & np.isfinite(ratio) & (mm["j_amp"] > mm["s_amp"])
print("ratio: %d of %d beats kept; percentiles 1/50/99: %s" % (keep_ratio.sum(), len(ratio),
                                                              np.round(np.percentile(ratio[keep_ratio], [1, 50, 99]), 2)))


def dose_label(lo, hi):
    a_, b_ = sessions.dose_at(v["changes"], lo), sessions.dose_at(v["changes"], hi - 1)
    return "%g %%" % a_ if a_ == b_ else "%g %% to %g %%" % (a_, b_)


def draw(sel, top_fn, ylabel, ylim, title, out, mode, label_x=None, subtitle=None, ref=None, panel="ratio",
         thesis=False):
    """thesis=True: no title or subtitle (the caption in the document carries them), fuller axis labels, and a
    vector PDF saved next to the PNG."""
    fig = plt.figure(figsize=(6.3, 5.1 if thesis else 5.4))
    left, right = 0.085, 0.975
    if not thesis:
        fig.text(left, 0.975, title, fontsize=8.5, fontweight="bold", color=INK, va="top")
    if subtitle and not thesis:                                      # what the figure shows, in words
        fig.text(left, 0.945, subtitle, fontsize=6.8, color=INK_2, va="top", linespacing=1.35)
    drop = 0.022 if subtitle and not thesis else 0                   # room for the two subtitle lines
    lift = 0.045 if thesis else 0                                    # thesis: the title's space goes to the plot
    strip = fig.add_axes([left, 0.872 - drop + lift, right - left, 0.026])
    top = fig.add_axes([left, 0.55 - drop + lift / 2, right - left, 0.31 + lift / 2], sharex=strip)
    xmax = END / 60
    # dose strip
    for level, a_, b_ in steps:
        strip.add_patch(Rectangle((a_ / 60, 0), (b_ - a_) / 60, 1, color=DOSE_COLOUR[level], linewidth=0))
        strip.text((a_ + b_) / 120, 0.5, "%g %% isoflurane" % level, ha="center", va="center", fontsize=6.5,
                   color="white" if level == 4 else INK)
    strip.set_ylim(0, 1)
    strip.axis("off")
    handles = top_fn(top)
    for _, a_, _b in steps[1:]:
        top.axvline(a_ / 60, color=GREY, linewidth=0.5, linestyle=(0, (2, 2)), zorder=1)
    top.set_xlim(0, xmax)
    top.set_ylim(*ylim)
    top.set_xticks(range(0, 30, 5))
    top.set_ylabel(ylabel)
    top.set_xlabel("Time (min)", labelpad=2, loc="right")             # thesis: the caption says "since the start"
    if label_x is not None:                                          # where no connecting line crosses it
        top.xaxis.set_label_coords(label_x, -0.11)
        top.xaxis.label.set_horizontalalignment("center")
    if subtitle and not thesis:                                      # the subtitle takes the line: legend inside
        if handles:
            top.legend(handles=handles, loc="lower left", markerscale=6, ncol=len(handles), handlelength=1.6)
    elif handles:
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, 0.995 if thesis else 0.947),
                   markerscale=6, ncol=len(handles), handlelength=1.6)
    if ref is not None:                                              # the line that splits R taller / J taller
        value, above, below, x_above, x_below = ref
        top.axhline(value, color=INK_2, linewidth=0.8, zorder=3)
        top.text(x_above, value + 0.06, above, ha="center", va="bottom", fontsize=6.5, color=ORANGE,
                 fontweight="bold", zorder=6)
        top.text(x_below, value - 0.08, below, ha="center", va="top", fontsize=6.5, color=GREEN,
                 fontweight="bold", zorder=6)                             # under the title, clear of the window letters
    # the small panels, centred below their moment where possible
    width = 0.155 if len(sel) == 4 else 0.128
    lefts, prev = [], left - 1
    for _, lo, hi in sel:
        centre = left + (right - left) * (lo + hi) / 120 / xmax
        x0 = min(max(centre - width / 2, left, prev + 0.014), right - width)
        lefts.append(x0)
        prev = x0 + width
    shift = max(0, lefts[-1] + width - right)
    lefts = [x - shift for x in lefts]
    for n, ((letter, lo, hi), x0) in enumerate(zip(sel, lefts)):
        i = windows.index((letter, lo, hi))
        p, curve = avg[i]
        when = whens[i]
        top.axvspan(min(when) / 60, max(when) / 60, color=ORANGE, alpha=0.2, linewidth=0, zorder=3)
        top.text((lo + hi) / 120, 0.965, letter, transform=top.get_xaxis_transform(), ha="center", va="top",
                 fontsize=7, fontweight="bold", color=ORANGE)
        ax = fig.add_axes([x0, 0.075, width, 0.29])
        ax.axhline(0, color=LIGHT, linewidth=0.6, zorder=0)
        if mode == "pq":
            ax.axvspan(p["P on"], p["P off"], color=ORANGE, alpha=0.13, linewidth=0)
            ax.axvspan(p["QRS on"], p["QRS off"], color=BLUE, alpha=0.11, linewidth=0)
            ax.plot(tq, curve, color=BLUE, linewidth=1.0)
            ax.annotate("", (p["P on"], -0.57), (p["QRS on"], -0.57),
                        arrowprops=dict(arrowstyle="<->", color=INK_2, lw=0.6, shrinkA=0, shrinkB=0))
            ax.text((p["P on"] + p["QRS on"]) / 2, -0.545, "PQ %.1f ms" % (p["QRS on"] - p["P on"]), ha="center",
                    va="bottom", fontsize=5.8, color=INK)
            if thesis and n == 0:                                    # name the two shaded bands once, on panel A
                ax.text((p["P on"] + p["P off"]) / 2, 0.6, "P", ha="center", va="bottom", fontsize=6, color=ORANGE,
                        fontweight="bold")
                ax.text((p["QRS on"] + p["QRS off"]) / 2, 0.6, "QRS", ha="center", va="bottom", fontsize=6,
                        color=BLUE, fontweight="bold")
            ax.set_xlim(-90, 60)
            ax.set_xticks([-50, 0, 50])
            ax.set_ylim(-0.64, 0.7)
            ax.set_yticks([-0.4, 0, 0.4])
        else:
            p, curve = avg_exact[(letter, lo, hi)]                   # exact R-time alignment keeps the peak heights
            ax.plot(EXACT_MS, curve, color=BLUE, linewidth=1.0)
            at = {key: (p[key][0], np.interp(p[key][0], EXACT_MS, curve)) for key in ("R", "S", "J")}
            s_level = at["S"][1]
            ax.plot([at["S"][0] - 3, at["J"][0] + 4], [s_level, s_level], color=GREY, linewidth=0.5, linestyle=(0, (2, 2)))
            for key, colour in (("R", ORANGE), ("J", GREEN)):
                ax.plot([at[key][0], at[key][0]], [s_level, at[key][1]], color=colour, linewidth=1.6, alpha=0.75,
                        solid_capstyle="butt")
            for key, colour, dy, va in (("R", ORANGE, 0.04, "bottom"), ("S", INK, -0.04, "top"), ("J", GREEN, 0.04, "bottom")):
                ax.plot(*at[key], "o", color=colour, markersize=2.6, zorder=5)
                ax.text(at[key][0], at[key][1] + dy, key, ha="center", va=va, fontsize=6, color=colour,
                        fontweight="bold")
            if panel == "heights":                                   # the two heights of this averaged beat, in mV
                ax.text(0.97, 0.97, "R − S %.2f mV" % ((p["R"][1] - p["S"][1]) / 1000), transform=ax.transAxes,
                        ha="right", va="top", fontsize=6, color=ORANGE, fontweight="bold")
                ax.text(0.97, 0.88, "J − S %.2f mV" % ((p["J"][1] - p["S"][1]) / 1000), transform=ax.transAxes,
                        ha="right", va="top", fontsize=6, color=GREEN, fontweight="bold")
            else:
                ax.text(0.97, 0.97, "ratio %.2f" % ratio_of(p), transform=ax.transAxes, ha="right", va="top",
                        fontsize=6, color=INK)
            if n == 0 and panel != "heights":                        # name the two bars once, in panel A's empty corner
                ax.text(0.97, 0.13, "R − S", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                        color=ORANGE, fontweight="bold")
                ax.text(0.97, 0.04, "J − S", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                        color=GREEN, fontweight="bold")
            ax.set_xlim(-12, 30)
            ax.set_xticks([-10, 0, 10, 20])
            ax.set_ylim(-0.6, 0.95 if panel == "heights" else 0.75)   # room for the two values above R
            ax.set_yticks([-0.4, 0, 0.4])
        if n:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("ECG (mV)")
        ax.set_title("%s  %s" % (letter, dose_label(lo, hi)), loc="left", fontsize=7, fontweight="bold", color=INK, pad=9)
        ax.text(0, 1.015, "%.1f-%.1f min" % (min(when) / 60, max(when) / 60), transform=ax.transAxes, fontsize=6,
                color=INK_2, va="bottom")
        fig.add_artist(ConnectionPatch(xyA=((lo + hi) / 120, 0.0), coordsA=top.get_xaxis_transform(),
                                       xyB=(0.5, 1.2), coordsB=ax.transAxes, color="#bdbab0", linewidth=0.6))
    fig.text((left + right) / 2, 0.012, "Time from R peak (ms)" if thesis else "Time from R (ms)", ha="center",
             fontsize=7.5, color=INK)
    fig.savefig(out)
    if thesis:
        fig.savefig(out[:-4] + ".pdf")                               # vector copy for the thesis
    plt.close(fig)
    print("saved", out)


grid = np.arange(0.25, END / 60, 1 / 6)


def median_line(t, y):
    """Every 10 s, the median of the values in the 30 s around (gaps where fewer than 30 beats)."""
    return np.array([np.median(y[np.abs(t - x) < 0.25]) if np.sum(np.abs(t - x) < 0.25) >= 30 else np.nan for x in grid])


def top_dots(values, keep, dots=True, line_legend=False):
    """Every beat as a grey dot (unless dots=False) and the median of the beats in 30 s as a blue line."""
    def fn(top):
        t, y = mm["t"][keep], values[keep]
        top.grid(axis="y", color=LIGHT, linewidth=0.5)
        b_, = top.plot(grid, median_line(t, y), color=BLUE, linewidth=1.6, zorder=4, label="median of the beats in 30 s")
        if not dots:
            return [b_] if line_legend else []                       # else the subtitle says what the line is
        a_, = top.plot(t, y, ".", color=DOTS, markersize=1.1, markeredgewidth=0, alpha=0.35, rasterized=True, zorder=2,
                       label="single beats")
        return [a_, b_]
    return fn


def top_filled(top):
    """The ratio with the area between its median and 1 shaded: orange where R is taller, green where J is."""
    t, y = mm["t"][keep_ratio], ratio[keep_ratio]
    line = median_line(t, y)
    top.grid(axis="y", color=LIGHT, linewidth=0.5)
    top.plot(t, y, ".", color=DOTS, markersize=1.0, markeredgewidth=0, alpha=0.25, rasterized=True, zorder=2)
    top.axhline(1, color=INK_2, linewidth=0.7, zorder=3)
    up = top.fill_between(grid, 1, line, where=line >= 1, interpolate=True, color=ORANGE, alpha=0.3, linewidth=0,
                          zorder=3, label="R taller than J")
    down = top.fill_between(grid, 1, line, where=line < 1, interpolate=True, color=GREEN, alpha=0.3, linewidth=0,
                            zorder=3, label="J taller than R")
    med, = top.plot(grid, line, color=BLUE, linewidth=1.4, zorder=4, label="median of the beats in 30 s")
    return [med, up, down]


def top_voltage(top):
    """The two heights themselves, in mV: R above S and J above S, the median of the beats in 30 s (no dots)."""
    t = mm["t"][keep_ratio]
    rs = (mm["r_amp"] - mm["s_amp"])[keep_ratio] / 1000
    js = (mm["j_amp"] - mm["s_amp"])[keep_ratio] / 1000
    top.grid(axis="y", color=LIGHT, linewidth=0.5)
    a_, = top.plot(grid, median_line(t, rs), color=ORANGE, linewidth=1.7, zorder=4, label="R − S: height of R above S")
    b_, = top.plot(grid, median_line(t, js), color=GREEN, linewidth=1.7, zorder=4, label="J − S: height of J above S")
    print("voltage: R-S median %.2f mV in the first 2 min, %.2f at 13-15 min, %.2f in the last 2 min; J-S %.2f, %.2f, %.2f" % (
        np.median(rs[t < 2]), np.median(rs[(t > 13) & (t < 15)]), np.median(rs[t > 27.4]),
        np.median(js[t < 2]), np.median(js[(t > 13) & (t < 15)]), np.median(js[t > 27.4])))
    return [a_, b_]


def top_violin(top):
    """For the 5 min around each averaged beat below, how the ratio of all those beats is spread."""
    t, y = mm["t"][keep_ratio], ratio[keep_ratio]
    top.grid(axis="y", color=LIGHT, linewidth=0.5)
    bins = [(change[1] / 60, 2.5)] + [(k - 2.5, k + 2.5) for k in (5, 10, 15, 20, 25)]
    data = [y[(t >= lo) & (t < hi)] for lo, hi in bins]
    pos = [(lo + hi) / 2 for lo, hi in bins]
    parts = top.violinplot(data, positions=pos, widths=[0.85 * (hi - lo) for lo, hi in bins], showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(BLUE)
        body.set_edgecolor(BLUE)
        body.set_alpha(0.28)
        body.set_linewidth(0.6)
    q1, med, q3 = np.array([np.percentile(x, [25, 50, 75]) for x in data]).T
    top.vlines(pos, q1, q3, color=INK, linewidth=2.6, zorder=4)
    top.scatter(pos, med, s=11, color="white", edgecolor=INK, linewidth=0.6, zorder=5)
    for (lo, hi), x, n in zip(bins, med, data):
        print("violin %.1f-%.1f min: %d beats, median %.2f" % (lo, hi, len(n), x))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [Patch(facecolor=BLUE, alpha=0.28, edgecolor=BLUE, label="spread of all beats in the 5 min"),
            Line2D([], [], color=INK, linewidth=2.6, label="middle half"),
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK, markersize=0.7,
                   label="median")]


pq_keep = mm["keep"]
draw(FIVE_PQ, top_dots(mm["pq"], pq_keep), "PQ interval (ms)", (20, 95), "",
     output("thesis", "pq_every_beat.png"), "pq", thesis=True)
draw(FIVE, top_dots(ratio, keep_ratio, dots=False, line_legend=True), "(R − S)/(J − S)\nR height / J height",
     (0.7, 1.35), "", output("thesis", "r_vs_j.png"), "rsj", thesis=True,
     ref=(1.0, "above 1: R taller than J", "below 1: J taller than R", 13.6, 3.4))


# ---------------------------------------------------------------- the numbers quoted in the text (minutes on the run clock)
def fitted_tau(t, y, lo, hi):
    """Time constant (min) and its standard error of an exponential through the single beats from lo to hi."""
    s = (t >= lo) & (t < hi)
    x, v_ = t[s] - lo, y[s]
    p, c = curve_fit(exponential, x, v_, p0=(v_[-1], v_[0] - v_[-1], 3), maxfev=20000)
    return p[2], np.sqrt(c[2, 2])


at = {level: when / 60 for level, when in change.items()}
end = END / 60
t_pq, pq = mm["t"][pq_keep], mm["pq"][pq_keep]
line_pq = median_line(t_pq, pq)
top_i = np.nanargmax(line_pq)
known = np.isfinite(line_pq)
off_line = np.abs(pq - np.interp(t_pq, grid[known], line_pq[known])) > 10
print("PQ: %.1f ms in the last 2 min at 2 %%; median line peaks at %.1f ms at %.2f min (0 %% from %.2f min); "
      "%.1f ms in the last 2 min; %.1f %% of the kept beats more than 10 ms from the line" % (
          np.median(pq[(t_pq >= at[4] - 2) & (t_pq < at[4])]), line_pq[top_i], grid[top_i], at[0],
          np.median(pq[t_pq > end - 2]), 100 * off_line.mean()))
print("PQ time constants: rise at 4 %% %.1f ± %.1f min, fall at 0 %% %.1f ± %.1f min" % (
    *fitted_tau(t_pq, pq, at[4], at[0]), *fitted_tau(t_pq, pq, at[0], end)))
t_r, r_ = mm["t"][keep_ratio], ratio[keep_ratio]
line_r = median_line(t_r, r_)
low_i = np.nanargmin(line_r)
below = grid[np.isfinite(line_r) & (line_r < 1)]
rs = (mm["r_amp"] - mm["s_amp"])[keep_ratio] / 1000
js = (mm["j_amp"] - mm["s_amp"])[keep_ratio] / 1000
print("(R - S)/(J - S): %.2f in the first 2 min, below 1 from %.2f min (4 %% from %.2f min), lowest %.2f at %.1f min, "
      "%.2f in the last 2 min" % (np.median(r_[t_r < 2]), below[0], at[4], line_r[low_i], grid[low_i],
                                  np.median(r_[t_r > end - 2])))
print("R - S %.2f mV in the first 2 min, %.2f mV at 13-15 min; J - S median line %.2f to %.2f mV; "
      "J / R from the baseline up to %.2f" % (np.median(rs[t_r < 2]), np.median(rs[(t_r > 13) & (t_r < 15)]),
                                             np.nanmin(median_line(t_r, js)), np.nanmax(median_line(t_r, js)),
                                             np.nanmax(median_line(t_r, (mm["j_amp"] / mm["r_amp"])[keep_ratio]))))

