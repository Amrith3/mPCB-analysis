"""Where the ECG's frequencies lie against what our board records, and what they are used for. Two
figures; the second reads outputs/isoflurane/table.csv, so run isoflurane/table.py first. Both are
also put in one file: ecg_frequency_and_applications.png (the range chart above the applications chart) and
ecg_frequency_and_applications.pdf (one page each).

ecg_frequency_ranges.png: Figure 1, a range chart on linear axes. Each band is a bar from its lowest
to its highest frequency, with our board's band (from the ECG chip's 0.5 Hz high-pass to its 153.6 Hz
low-pass) shaded; the part of a published band outside it is faded. Ours are solid red bars,
published bands lines with a dot at each end (blue mouse, grey human). Recorders and waveforms share
one axis, 0 to 650 Hz; the rhythms, all below 12 Hz, get their own, 0 to RHYTHM_HZ, and are not
faded, because they are read from the R-wave times, which the band does not limit. Beside each band
are the uses that need it, with the applications chart's answers in its colours (USES). Mains lines in
our ECG are marked above the plot. All our values come from the ECG.

ecg_applications.png: a chart of the uses of the mouse ECG that our data and a published study both
speak to. Each row: what the ECG must show (with its source), what our data show, and the answer
(Yes: shown in our mice; Possible: our board keeps what the use needs, not tested; Limited: only
part of it works; No: outside our board). Anaesthesia depth from the heart rate (Tomsits et al.
2023, Discussion); first-degree AV block, a PQ above 60 ms (Merentie et al. 2015, p. 11); heart
attack, a smaller R wave and new Q waves (Merentie et al. 2015, p. 7); atrial fibrillation and
second- and third-degree AV block, which need every beat's P wave (Calvet & Seebeck 2023, pp.
169-170); autonomic tone from HRV (Tomsits et al. 2023, Methods; Shaffer & Ginsberg 2017 on
breathing); and the high-frequency QRS (Sedaghat et al. 2017, Results), outside our board. Our
values are the first stretch at 1, 2 and 4 % in the three runs (outputs/isoflurane/table.csv); how
far a single beat's P wave and QRS stand above the noise is worked out here (wave_sizes).

Our ECG's power: every stretch at one dose in each run of stats.RUNS, its last 2 min
(sessions.dose_averages). The averaged beat of the stretch is read every 1/8192 s, the straight line
through its ends is taken off, then FFT; the power reaches up to the frequency below which 98 % of
the energy lies, as Ai et al. (1996) give it for the mouse ECG. The median over the stretches is
drawn.
Heart rate: from the ECG's R-R intervals every 10 s in every session, 1st to 99th percentile.
Our HRV: from 0.15 Hz, as published, up to half the heart rate, because the R-R intervals come one
per beat and so hold no rhythm faster than half the heart rate: 2.3 Hz at our slowest heart, 4.4 Hz
at our fastest.
Mains: the lines at 50 Hz and its multiples that stand at least 3 x above the spectrum next to them
(Welch, 4 s pieces); the notches take them out.

Published: Kligfield et al. 2007 (Circulation 115:1306): diagnostic ECG, clinical monitor, slowest
human heart rate. Bhadouria et al. 2025 (Signal Image Video Process 19:231): fastest human heart rate,
mouse heart rate. Shaffer & Ginsberg 2017 (Front Public Health 5:258): breathing and HRV. Tomsits et al. 2023
(Lab Anim 52:85): mouse HRV. Sedaghat et al. 2017 (J Electrocardiol 50:323): implanted telemetry,
high-frequency QRS. Ai et al. 1996 (Sheng Li Xue Bao 48:512): the mouse ECG's power. Merentie et al. 2015 (Physiol Rep 3:e12639): PQ and
QRS in young mice under isoflurane, AV-block limit, infarction. Calvet & Seebeck 2023 (Mamm Genome
34:166): arrhythmias and AV blocks.
"""
import contextlib
import csv
import io
import os
import sys
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import patheffects, transforms
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the main folder
from mpcb import analysis, filters, plotting, stats  # noqa: E402
from mpcb.plotting import BLUE, INK, INK_2  # noqa: E402
from mpcb.recording import output  # noqa: E402
from mpcb.sessions import SESSIONS, Session, ecg_points  # noqa: E402

BOARD_HZ = (0.5, 153.6)             # the ECG chip's high-pass, and its low-pass as set since 24 Sep 2026
RED = "#c8322b"
GREY = "#8c8c8c"
SHADE = "#f8e6e5"                   # our board's band
SERIES = [("human, published", GREY), ("mouse, published", BLUE), ("mouse, ours", RED)]
RHYTHM_HZ = 15                      # the rhythms' own axis runs 0 to this

# recorders: (name, 0 human published / 1 mouse published / 2 ours, band)
RECORDERS = [
    ("Diagnostic ECG (human)", 0, (0.05, 150)),
    ("Clinical monitor (human)", 0, (0.5, 40)),
    ("Implanted telemetry (mouse)", 1, (1, 200)),
    ("Our board", 2, BOARD_HZ),
]
# the numbered items: (number, name, waveform or rhythm, human, mouse published); a band is a list of
# (low, high) parts, or None for no row (the waveforms are shown for the mouse only); ours below, from the data
ITEMS = [
    (1, "Whole ECG, 98 % of power", "waveform", None, [(0, 300)]),
    (2, "High-frequency QRS", "waveform", None, [(200, 500)]),
    (3, "Heart rate", "rhythm", [(0.67, 3.3)], [(4, 11)]),
    (4, "HRV", "rhythm", [(0.04, 0.4)], [(0.15, 5)]),
]
# under each item: the uses that need it, with the answer the applications chart gives (keep the two alike)
USES = {1: [("First-degree AV block", "Yes"), ("Heart attack", "Possible"), ("Atrial fibrillation", "Limited"),
            ("2nd/3rd-degree AV block", "Limited")],
        2: [("Scar and nerve loss", "No")],
        3: [("Anaesthesia depth", "Yes")],
        4: [("Autonomic tone", "Limited")]}
# the applications chart
AV_BLOCK_MS = 60          # PQ above this is a first-degree AV block (Merentie et al. 2015, p. 11)
PQ_MS = (43.6, 3.2)       # PQ and QRS, young mice under isoflurane (Merentie et al. 2015, Fig. 1A, p. 5)
QRS_MS = (10.8, 1.2)
HF_QRS_HZ = (200, 500)    # Sedaghat et al. 2017, Results
ANSWERS = {"Yes": ("#1e6b2a", "#dff0e1"), "Possible": ("#7a5c00", "#fbefc4"),     # text colour, background
           "Limited": ("#9a4a00", "#fde0c8"), "No": ("#a3231b", "#f8dcda")}


def beat_spectrum(t_ms, beat):
    """Frequencies (Hz) and energy spectrum of the averaged beat: read every 1/8192 s (cubic spline),
    the straight line through its ends taken off, zeros added to 2^17 points (0.06 Hz steps), FFT."""
    wave = CubicSpline(t_ms, beat)(np.arange(t_ms[0], t_ms[-1], 1000 / 8192))
    wave = wave - np.linspace(wave[0], wave[-1], len(wave))
    return np.fft.rfftfreq(2 ** 17, 1 / 8192), np.abs(np.fft.rfft(wave, 2 ** 17)) ** 2


def power_top(f, energy, share=0.98):
    """The frequency (Hz) below which the share of the energy lies."""
    total = np.cumsum(energy)
    return f[np.searchsorted(total / total[-1], share)]


def wave_sizes(t_ms, dose):
    """How many times the noise of a single beat the P wave and the QRS stand: their height on the
    averaged beat over the spread between single beats on the flat stretch before the P wave, the ECG
    filtered as for the averaged beat and cut at the R waves (analysis.r_waves). Also the share of
    single beats in which the P wave is found: the mean over its span, less the beat's level before it,
    above the 95th percentile of the same mean over an equally long piece of the flat stretch (so 5 %
    of beats would pass by noise alone). The P wave only where isoflurane/table.py times it: its onset
    and end repeat within 2 ms in the odd and the even beats, and the mains is not in step with them."""
    t, ecg, fs = dose["raw"]
    x = filters.notches(filters.ecg_highpass(ecg, fs), fs, filters.MAINS_HZ)
    first = int(round(-t_ms[0] / 1000 * fs))
    with contextlib.redirect_stdout(io.StringIO()):
        r = analysis.r_waves(ecg, fs)
    beats = np.array([x[i - first:i - first + len(t_ms)] for i in r if first <= i <= len(x) - len(t_ms) + first])
    beat, p = dose["beat"], ecg_points(t_ms, dose["beat"])
    flat, span = t_ms < p["P on"] - 2, (t_ms >= p["P on"]) & (t_ms <= p["P off"])
    base = np.median(beat[t_ms < p["P on"]])
    p_size = np.max(np.abs(beat[span] - base))
    qrs_size = np.ptp(beat[(t_ms >= p["QRS on"]) & (t_ms <= p["QRS on"] + 15)])
    noise = np.median(np.std(beats[:, flat], axis=0))
    level = np.median(beats[:, flat], axis=1)
    sign = np.sign(beat[span].mean() - base)
    in_p = sign * (beats[:, span].mean(axis=1) - level)
    in_flat = sign * (beats[:, np.flatnonzero(flat)[:span.sum()]].mean(axis=1) - level)
    found = 100 * np.mean(in_p > np.percentile(in_flat, 95))
    odd, even = [ecg_points(t_ms, half) for half in dose["halves"]]
    timed = (all(abs(odd[k] - even[k]) <= 2 for k in ("P on", "P off"))
             and abs(dose["rr_ms"] - 20 * round(dose["rr_ms"] / 20)) > 1.5)
    return {"P": p_size / noise if timed else np.nan, "QRS": qrs_size / noise, "found": found if timed else np.nan}


# ours: the ECG's power, rates, mains; how far each wave stands above a single beat's noise
power98 = []
mains = {f0: [] for f0 in filters.MAINS_HZ}
above_noise = {"P": [], "QRS": [], "found": []}   # the first stretch at 1, 2 and 4 % of each run
for run in stats.RUNS:
    with contextlib.redirect_stdout(io.StringIO()):
        doses = Session(run).dose_averages()
    t_ms = doses["t_ecg"]
    seen = set()
    for dose in doses["doses"]:
        power98.append(power_top(*beat_spectrum(t_ms, dose["beat"])))
        if dose["level"] in (1, 2, 4) and dose["level"] not in seen:
            seen.add(dose["level"])
            for wave, size in wave_sizes(t_ms, dose).items():
                above_noise[wave].append(size)
        t, ecg, rate = dose["raw"]
        f, power = welch(ecg, fs=rate, nperseg=int(4 * rate), scaling="spectrum")
        for f0 in mains:
            near = (np.abs(f - f0) > 2) & (np.abs(f - f0) < 6)
            line = np.sqrt(2 * power[np.argmin(np.abs(f - f0))])
            mains[f0].append(line if line > 3 * np.sqrt(2 * np.median(power[near])) else np.nan)
mains = {f0: np.nanmedian(sizes) for f0, sizes in mains.items() if np.sum(~np.isnan(sizes)) > len(sizes) / 2}
with contextlib.redirect_stdout(io.StringIO()):
    every = [Session(name).vitals() for name in SESSIONS]
heart = np.nanpercentile(np.concatenate([v["hr"] for v in every]), [1, 99]) / 60
print("  heart rate %.2f-%.1f Hz, mains %s" % (*heart, ", ".join("%.0f µV at %d Hz" % (v, f0) for f0, v in mains.items())))
print("  98 %% of the beat's power below %.0f Hz (%.0f to %.0f)" % (np.median(power98), min(power98), max(power98)))
print("  a single beat's P wave %.1f-%.1f x the noise (%d stretches), QRS %.0f-%.0f x; P found in %s %% of beats"
      % (np.nanmin(above_noise["P"]), np.nanmax(above_noise["P"]), np.sum(np.isfinite(above_noise["P"])),
         min(above_noise["QRS"]), max(above_noise["QRS"]), ", ".join("%.0f" % v for v in above_noise["found"])))


def rounded(value):
    """Two significant figures below 10, whole numbers above."""
    return "%g" % float("%.2g" % value) if value < 10 else "%.0f" % value


# ours: number -> (parts, text)
OURS = {
    1: ([(0, np.median(power98))], "0–%s" % rounded(np.median(power98))),
    3: ([tuple(heart)], "%s–%s" % (rounded(heart[0]), rounded(heart[1]))),
    4: ([(0.15, heart[0] / 2)], "0.15–%s" % rounded(heart[0] / 2)),    # up to half our slowest heart rate
}


def published(parts):
    """A published band: its parts and its text, the lowest to the highest frequency."""
    return parts, "%g–%g" % (parts[0][0], parts[-1][1])


def rows():
    """The rows of the chart: (group title, [(number, row name, [human, published, ours])]), each of
    the three None (no row for it) or (parts, text)."""
    recorders = []
    for name, k, (low, high) in RECORDERS:
        series = [None, None, None]
        series[k] = ([(low, high)], "%g–%g" % (low, high))
        recorders.append(("", name, series))
    out = [("Recorders", recorders)]
    for kind, title in [("waveform", "ECG waveform: must lie inside the recorded band"),
                        ("rhythm", "Rhythms: measured from the R-wave times (0–%d Hz)" % RHYTHM_HZ)]:
        found = []
        for n, name, k, human, pub in ITEMS:
            if k == kind:
                series = [published(b) if b else None for b in (human, pub)]
                series.append(OURS.get(n))
                found.append((str(n), name, series))
        out.append((title, found))
    return out


def tint(color, keep=0.32):
    """The colour mixed with white; keep is the share of the colour left."""
    return tuple(keep * c + (1 - keep) for c in to_rgb(color))


def bar(ax, at, parts, color):
    """Our band as a solid bar."""
    for low, high in parts:
        ax.barh(at, high - low, left=low, height=0.3, color=color, edgecolor="white", linewidth=0.8, zorder=2)


def interval(ax, at, parts, color, cut):
    """A published band as a line with a dot at each end. In rows the board's band cuts (recorders and
    waveforms), the part outside it is faded."""
    def shade(inside, keep=0.32):
        return color if inside or not cut else tint(color, keep)

    for low, high in parts:
        edges = sorted({low, high, *[e for e in BOARD_HZ if cut and low < e < high]})
        for a, b in zip(edges[:-1], edges[1:]):
            ax.plot([a, b], [at, at], color=shade(BOARD_HZ[0] <= a and b <= BOARD_HZ[1]), linewidth=2.2,
                    solid_capstyle="butt", zorder=2)
    for end in (parts[0][0], parts[-1][1]):      # a dot at the lowest and the highest only
        ax.plot(end, at, "o", color=shade(BOARD_HZ[0] <= end <= BOARD_HZ[1], 0.45), markersize=4.6,
                    markeredgecolor="white", markeredgewidth=0.9, zorder=3, clip_on=False)


def range_chart():
    """The bands as bars on linear frequency axes, our board's band shaded. Recorders and waveforms share
    one axis (0 to 650 Hz); the rhythms, all below 12 Hz, get their own (0 to RHYTHM_HZ). Each row's bars
    sit one under the other (human, published, ours) with their values at the bar ends; the row's
    number and name stand on the left, and the uses that need the item, with their answer in a coloured
    box, in two columns on the right."""
    slot, gap, line = 0.45, 0.55, 0.5         # height of one bar's place, space between rows, one use line
    names_at = -120                           # points left of the axes where the number column starts
    uses_at, answer_at = 10, 110              # points right of the axes: the use, the middle of its answer box
    layout, y, split = [], 0.0, None          # worked out first, so the figure's height fits the rows
    for title, found in rows():
        rhythm = title.startswith("Rhythms")  # rhythms come from R-wave times, which the band does not cut
        if rhythm:
            split = y
        y -= 0.6
        layout.append((y, title, None, rhythm))
        y -= 0.6
        for number, name, series in found:
            bars = [(s, color) for s, (_, color) in zip(series, SERIES) if s]
            uses = USES.get(int(number), []) if number else []
            block = max(slot * len(bars), line * len(uses))
            layout.append((y, None, (number, name, bars, uses, block, not rhythm), rhythm))
            y -= block + gap
    spans = [(split + 0.15, -0.15), (y + 0.2, split - 0.15)]     # data y of each axes: bottom, top
    cm = 0.509                                                   # cm per unit of y
    top_cm, middle_cm, bottom_cm = 2.55, 1.15, 3.0               # title and legend, the first axis, notes
    heights = [(t - b) * cm for b, t in spans]
    W, H = 16, top_cm + heights[0] + middle_cm + heights[1] + bottom_cm
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    left_cm, right_cm = (-names_at / 72 + 0.12) * 2.54, 1.9 * 2.54
    ax1 = fig.add_axes([left_cm / W, (H - top_cm - heights[0]) / H, 1 - (left_cm + right_cm) / W, heights[0] / H])
    ax2 = fig.add_axes([left_cm / W, bottom_cm / H, 1 - (left_cm + right_cm) / W, heights[1] / H])
    for ax, top_hz, step, (low, high) in [(ax1, 650, 100, spans[0]), (ax2, RHYTHM_HZ, 2, spans[1])]:
        ax.set_xlim(0, top_hz)
        ax.set_ylim(low, high)
        ticks = np.arange(0, top_hz + 0.1, step)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("frequency (Hz)")
        for f0 in ticks[1:]:
            ax.axvline(f0, color="#ebebeb", linewidth=0.6, zorder=0.3)
        ax.axvspan(*BOARD_HZ, color=SHADE, linewidth=0, zorder=0)
        for f0 in BOARD_HZ:
            if f0 < top_hz:
                ax.axvline(f0, color=RED, linewidth=0.6, zorder=0.5)

    beside = transforms.blended_transform_factory(ax1.transData, ax1.transAxes)    # x in Hz, y up the axes
    for x, text, color in [(np.mean(BOARD_HZ), "recorded by our board\n%g–%g Hz" % BOARD_HZ, INK),
                           (400, "cut by the\nlow-pass", INK_2)]:
        ax1.text(x, 1.015, text, transform=beside, ha="center", va="bottom", fontsize=6.5, color=color,
                 linespacing=1.15)
    ax1.plot(list(mains), [0.985] * len(mains), "v", color=GREY, markersize=4.5, transform=beside, clip_on=False,
             zorder=4)
    for text, x_points in [("Use", uses_at), ("Answer", answer_at - 19)]:
        ax1.annotate(text, (1, 1.015), xycoords="axes fraction", xytext=(x_points, 0), textcoords="offset points",
                     va="bottom", fontsize=7, fontweight="bold", color=INK)
    ax_points = ax1.get_position().width * fig.get_figwidth() * 72          # the axes' width in points

    def value(ax, x, at, text, shift=4, **style):
        """A value beside its bar, with a halo of the background behind it; one that would sit on the
        board's upper edge starts just past it."""
        if ax is ax1 and BOARD_HZ[1] - 15 < x < BOARD_HZ[1]:
            x = BOARD_HZ[1]
        halo = SHADE if BOARD_HZ[0] <= x < BOARD_HZ[1] else "white"
        ax.annotate(text, (x, at), xytext=(shift, 0), textcoords="offset points", va="center", fontsize=6.3,
                    zorder=4, annotation_clip=False,
                    path_effects=[patheffects.withStroke(linewidth=2.2, foreground=halo)], **style)

    def at_side(ax, text, at, x_points, axes_x=1, **style):
        ax.annotate(text, (axes_x, at), xycoords=("axes fraction", "data"), xytext=(x_points, 0),
                    textcoords="offset points", va="center", annotation_clip=False, **style)

    def answer_box(ax, answer, at):
        """The answer in a coloured box in the right-hand column."""
        ink, back = ANSWERS[answer]
        box = transforms.blended_transform_factory(ax.transAxes, ax.transData)
        ax.add_patch(FancyBboxPatch((1 + (answer_at - 19) / ax_points, at - 0.19), 38 / ax_points, 0.38,
                                    boxstyle="square,pad=0", transform=box, facecolor=back, edgecolor="none",
                                    clip_on=False, zorder=3))
        at_side(ax, answer, at, answer_at, ha="center", fontsize=6, fontweight="bold", color=ink)

    for y, title, row, rhythm in layout:
        ax = ax2 if rhythm else ax1
        if title:
            ax.axhspan(y - 0.45, y + 0.45, color="white", linewidth=0, zorder=0.7)     # a clean strip for the title
            at_side(ax, title, y, names_at, axes_x=0, fontweight="bold", fontsize=7.5, color=INK)
            continue
        number, name, bars, uses, block, cut = row
        middle = y - block / 2
        at_side(ax, number, middle, names_at, axes_x=0, color=INK_2)
        at_side(ax, name, middle, names_at + 14, axes_x=0, color=INK)
        for k, (use, answer) in enumerate(uses):
            at = middle + line * ((len(uses) - 1) / 2 - k)
            at_side(ax, use, at, uses_at, fontsize=6.3, style="italic", color=INK_2)
            answer_box(ax, answer, at)
        for k, ((parts, text), color) in enumerate(bars):
            at = middle + slot * ((len(bars) - 1) / 2 - k)
            if color == RED:                 # ours: solid bars; published: lines with a dot at each end
                bar(ax, at, parts, color)
            else:
                interval(ax, at, parts, color, cut)
            value(ax, parts[-1][1], at, text, color=INK_2)

    fig.text(0.012, 1 - 0.2 / H, "Frequency bands of the ECG against the band our board records", va="top",
             ha="left", fontweight="bold", fontsize=9)
    fig.legend([Line2D([], [], color=c, linewidth=2.2, marker="o", markersize=4.6, markeredgecolor="white")
                if c != RED else Patch(color=c) for _, c in SERIES]
               + [Line2D([], [], marker="v", color=GREY, linestyle="none", markersize=4.5), Patch(color=tint(GREY))],
               [n for n, _ in SERIES] + ["mains %s Hz in our ECG, notched out"
                                         % ", ".join("%d" % f0 for f0 in mains), "faded: the part our board cuts"],
               loc="upper center", bbox_to_anchor=(0.5, 1 - 0.75 / H), ncol=3, frameon=False)
    notes = ["Each mark runs from the lowest to the highest frequency of one item. Ours: power is the median of %d "
             "two-minute recordings, heart rate the 1st–99th percentile of %d sessions, HRV up to half our slowest heart "
             "rate; 2 mice, 0–4 %% isoflurane."
             % (len(power98), len(SESSIONS)),
             "Rhythms are read from the R-wave times, so the board only has to record the R wave; they are drawn on "
             "their own scale. Answer: whether our board can serve the use; the "
             "reasons are in the applications chart.",
             "Sources: Kligfield 2007, Bhadouria 2025, Shaffer & Ginsberg 2017, "
             "Sedaghat 2017, Ai 1996, Tomsits 2023."]
    fig.text(0.012, 0.15 / H, "\n".join(textwrap.fill(note, 138) for note in notes), va="bottom", ha="left",
             fontsize=6.5, color=INK_2, linespacing=1.3)
    plotting.save(fig, "ecg_frequency_ranges")
    return fig


def dose_table():
    """{run: {dose: row}} of outputs/isoflurane/table.csv at 1, 2 and 4 % (the first stretch at each)."""
    path = output("isoflurane", "table.csv")
    if not os.path.exists(path):
        raise SystemExit("Run isoflurane/table.py first: it writes outputs/isoflurane/table.csv.")
    runs = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["Isoflurane (%)"] in ("1", "2", "4"):
                runs.setdefault(row["Run"], {}).setdefault(int(row["Isoflurane (%)"]), row)
    return runs


def number_in(cell):
    """The first number of a table cell ("533 ± 6", "0.42 (0.40–0.44)"), nan for "-"."""
    try:
        return float(cell.split()[0])
    except ValueError:
        return np.nan


def applications_figure():
    """The uses of the mouse ECG that our data and a published study both speak to, as a chart: one
    row per use, with what the ECG must show (and its source), what our data show, and the answer."""
    runs = dose_table()

    def values(column, doses):
        found = [number_in(by_dose[d][column]) for by_dose in runs.values() for d in doses]
        return [v for v in found if not np.isnan(v)]

    def span(column, doses, form="%.0f"):
        found = values(column, doses)
        return (form + "–" + form) % (min(found), max(found))

    hr = "Heart rate (beats/min)"
    rows = [   # use, what the ECG must show, what our data show, answer, note under the answer
        ("Anaesthesia depth", "the heart rate, from the R-wave times (Tomsits 2023)",
         "fell from %s beats/min at 1 %% to %s at 4 %% isoflurane, in all 3 runs" % (span(hr, [1]), span(hr, [4])),
         "Yes", ""),
        ("First-degree AV block", "a PQ interval above %d ms (Merentie 2015)" % AV_BLOCK_MS,
         "PQ %s ms at 1–2 %%, as published (%g ± %g); %s ms at 4 %% in all 3 runs"
         % (span("PQ (ms)", [1, 2]), *PQ_MS, span("PQ (ms)", [4])), "Yes", ""),
        ("Heart attack (infarction)", "a smaller R wave and new Q waves (Merentie 2015)",
         "QRS %.1f ms, as published (%g ± %g), so its shape is kept; but the R wave's size moved %s µV between our "
         "recordings" % (np.median(values("QRS (ms)", [1, 2, 4])), *QRS_MS, span("R (µV)", [1, 2, 4])),
         "Possible", "before and after,\nsame mouse"),
        ("Atrial fibrillation; second- and third-degree AV block",
         "every beat's P wave: missing, or not followed by a QRS (Calvet 2023)",
         "the rhythm is clear, but a single beat's P wave stands only %.1f–%.1f times above the noise (the QRS "
         "%.0f–%.0f times), and a beat-by-beat search found it in %.0f–%.0f %% of beats, by recording"
         % (np.nanmin(above_noise["P"]), np.nanmax(above_noise["P"]), min(above_noise["QRS"]),
            max(above_noise["QRS"]), np.nanmin(above_noise["found"]), np.nanmax(above_noise["found"])),
         "Limited", "P wave only in\ngood recordings"),
        ("Autonomic tone (HRV)", "beat-to-beat change in the HF band, 1.5–5 Hz (Tomsits 2023)",
         "HF readable only up to half the heart rate (%s–%s Hz); RMSSD rose with dose, but breathing slowed to %s/min, "
         "which changes HRV by itself (Shaffer 2017)"
         % (rounded(heart[0] / 2), rounded(heart[1] / 2), span("Breathing (breaths/min)", [4])),
         "Limited", "longer, awake\nrecordings"),
        ("Scar and nerve loss after infarction", "high-frequency QRS, %d–%d Hz (Sedaghat 2017)" % HF_QRS_HZ,
         "our board records up to %g Hz and samples 512 times a second, so nothing above 256 Hz" % BOARD_HZ[1],
         "No", ""),
    ]
    columns = [("Use", 3.1, 24), ("What the ECG must show", 4.1, 37), ("What our data show", 5.6, 47),
               ("Answer", 2.3, 0)]                          # title, width (cm), wrap (characters)
    size, line = 6.5, 0.3                                   # font size (pt), line height (cm)

    def keep(text):
        """A number stays on one line with its unit."""
        for unit in (" %", " Hz", " ms", " µV", " beats", " runs", " times"):
            text = text.replace(unit, " " + unit[1:])
        return text.replace(" ± ", " ± ")

    cells = [[textwrap.wrap(keep(c), w) for c, (_, _, w) in zip(row[:3], columns)] for row in rows]
    heights = [max(max(len(c) for c in cell), 2 + (row[4].count("\n") + 1 if row[4] else 0)) * line + 0.25
               for cell, row in zip(cells, rows)]
    W, H = 16.0, 1.85 + sum(heights) + 1.45
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))

    def at(x, y):
        """cm from the top-left corner, as figure fractions."""
        return x / W, 1 - y / H

    def rule(y, color, width):
        fig.add_artist(Line2D([0.3 / W, (W - 0.3) / W], [1 - y / H] * 2, color=color, linewidth=width))

    fig.text(*at(0.3, 0.3), "Can our board answer it? Uses of the mouse ECG", fontsize=9, fontweight="bold", va="top")
    x = 0.3
    for title, width, _ in columns:
        fig.text(*at(x + 0.1, 1.1), title, fontsize=7, fontweight="bold", color=INK, va="top")
        x += width
    rule(1.65, INK, 0.8)
    y = 1.8
    for (use, needs, ours, answer, note), cell, height in zip(rows, cells, heights):
        x = 0.3
        for k, ((_, width, _), lines) in enumerate(zip(columns, cell)):
            fig.text(*at(x + 0.1, y + 0.12), "\n".join(lines), fontsize=size, va="top", linespacing=1.3,
                     color=INK if k == 0 else INK_2, fontweight="bold" if k == 0 else "normal")
            x += width
        ink, back = ANSWERS[answer]
        left, top = at(x + 0.1, y + 0.08)
        fig.add_artist(FancyBboxPatch((left, top - 0.46 / H), 1.75 / W, 0.46 / H,
                                      boxstyle="round,pad=0.002,rounding_size=0.006", facecolor=back,
                                      edgecolor="none", transform=fig.transFigure))
        fig.text(left + 0.875 / W, top - 0.23 / H, answer, fontsize=7.2, fontweight="bold", color=ink, ha="center",
                 va="center")
        if note:
            fig.text(*at(x + 0.1, y + 0.66), note, fontsize=6.1, color=ink, va="top", linespacing=1.2)
        y += height
        rule(y, "#dcdcdc", 0.5)
    notes = ["Yes: shown in our mice. Possible: our board keeps what the use needs, but it was not tested. Limited: only "
             "part of the use works. No: outside our board.",
             "Ours: the first stretch at 1, 2 and 4 % isoflurane (vaporizer setting) in 3 runs from 2 mice, last 2 min, "
             "averaged beats. Published PQ and QRS: young mice under isoflurane."]
    fig.text(*at(0.3, y + 0.25), "\n".join(textwrap.fill(n, 148) for n in notes), fontsize=6.2, color=INK_2, va="top",
             linespacing=1.35)
    plotting.save(fig, "ecg_applications")
    return fig


plotting.figure_style()
figures = {"ecg_frequency_ranges": range_chart(), "ecg_applications": applications_figure()}
with PdfPages(output("", "ecg_frequency_and_applications.pdf")) as pdf:      # one page each
    for fig in figures.values():
        pdf.savefig(fig)
pieces = [Image.open(output("", name + ".png")).convert("RGB") for name in figures]
gap = 90                                     # pixels of white between the two
both = Image.new("RGB", (max(p.width for p in pieces), sum(p.height for p in pieces) + gap), "white")
both.paste(pieces[0], (0, 0))
both.paste(pieces[1], (0, pieces[0].height + gap))
both.save(output("", "ecg_frequency_and_applications.png"), dpi=pieces[0].info.get("dpi", (300, 300)))
plt.show()
