# mPCB analysis

Python code behind the figures and tables of the Master's thesis on the mouse sensor board. It reads the
ECG, PPG and skin temperature recordings, filters them, finds the heartbeats and breaths, checks the
signal quality and follows the vital signs through the isoflurane doses. Every figure and table of the
thesis that comes from our recordings has a script here.

## Folders

| Folder or file | What it is |
|---|---|
| `mpcb/` | The shared code that reads, filters and measures the recordings; every script uses it |
| `thesis/` | One script per thesis figure, and the setup photo Figure 4.1 uses |
| `scripts/` | Scripts for the tables and the numbers given in the text |
| `isoflurane/` | The values at each isoflurane dose (Tables 5.3 and 6.1) |
| `data/` | The recordings, one zip per session plus the bench recordings on human skin, unzipped the first time they are used |
| `outputs/` | Every figure and table the scripts make; created when a script runs, not kept in git |
| `METHODS.md` | How each filter and measurement works, how the methods were checked, and the sources |
| `requirements.txt` | The package versions the results were made with |

## Running it

Python 3.13 is needed. Install the packages once, then run any script from this folder:

```
py -3.13 -m pip install -r requirements.txt
py -3.13 scripts/checks.py
```

`checks.py` tries every method on made-up signals with a known answer and ends with "all checks passed".

## Figures

| Thesis | Script | Saved in `outputs/thesis/` | Recordings |
|---|---|---|---|
| Figure 2.3 | `thesis/fig_background.py` | `butterworth_gain.png`: Butterworth gain, drawn from formulas; also `ppg_breathing_modulations.png` (no longer in the thesis) | none |
| Figure 4.1 | `thesis/fig_system_overview.py` | `system_overview.png`: the setup photo and 4 s of each signal stage | `FILE` |
| Figure 4.8 | `thesis/fig_r_detection.py` | `r_detection.png`: the three steps of the R-wave detector on one 30 s piece | `FILE` |
| (removed) | `thesis/fig_electrode_types.py` | `electrode_types.png` (no longer in the thesis): gelled electrodes against copper plates | 22 and 26 Oct, 30 g |
| Figure 5.1 | `thesis/fig_reference_recording.py` | `reference_recording.png`: ECG and averaged beat (mains fitted out for the beat) | `FILE` |
| Figure 5.2 | `thesis/fig_ecg_spectrum_filters.py` | `ecg_spectrum_filters.png`: the ECG spectrum after each filter | `FILE` |
| Figure 5.3 | `thesis/fig_human_bench.py` | `human_bench.png`: bench recording on human skin, with the finger temperature | bench, 9 Jul |
| Figure 5.4 | `scripts/simultaneous.py` | `simultaneous.png` (in `outputs/`): ECG and PPG at the same time | `FILE` |
| Section 5.5 numbers | `thesis/fig_ppg_heart_breath.py` | `ppg_heart_breath.png` (no longer in the thesis); prints the heart and breathing peaks of the infrared spectrum | `FILE` |
| Figure 5.5 | `thesis/fig_ppg_pulse_doses.py` | `ppg_pulse_doses.png`: the averaged PPG pulse at each dose, labelled with the perfusion index in % of 1 % | 26 Oct |
| Figure 5.6 | `thesis/fig_skin_temperature.py` | `skin_temperature.png`: the dose and the skin temperature over a run | 26 Oct |
| Figures 5.8, 5.9 | `thesis/fig_pq_and_rj.py` | `pq_every_beat.png`, `r_vs_j.png`: PQ and (R - S)/(J - S) of every beat (uses `thesis/pq_every_beat.py`); prints the PQ, time constants and R/J values of Section 5.6 | 26 Oct |
| Figure 5.7 | `thesis/fig_breathing_heart_rate.py` | `breathing_heart_rate.png`: breathing and heart rate as the dose changes | 26 Oct, the 3 dose runs |
| Figure 6.1 | `thesis/fig_ecg_bands.py` | `ecg_bands.png`: ECG frequency bands against the band of the board; prints the 98 % power frequency and the heart-rate range | 26 Oct, the 3 dose runs, and all 5 runs |
| Figure 6.2 | `thesis/fig_random_trigger.py` | `random_trigger.png`: ECG averaged on the R waves against averages on random times | `FILE` |

## Tables and numbers

| Thesis | Script | What it gives | Recordings |
|---|---|---|---|
| Table 5.1 | `scripts/notch_differences.py` | `notch_differences.png`: the mains and the ECG each notch removes | `FILE`; the table: the 18 recordings with a usable ECG |
| Table 5.2 | `scripts/checks.py` | the tests on made-up signals (printed) | made-up signals, `FILE` for real noise |
| Tables 5.3, 6.1 | `isoflurane/table.py` | `isoflurane/*.csv`: the values at each dose; prints the heart rate per dose of the two mice | the 3 dose runs |
| Table 5.4 | `scripts/pulse_arrival.py` | `pulse_arrival.csv`: pulse arrival time and PQ in every 30 s window; prints the table per dose | the 3 dose runs |
| Sections 5.1, 5.5 | `scripts/quality.py` | `quality.csv`: lost and clipped samples, signal quality of every recording | all 20 |
| Section 5.3 | `scripts/filter_effect.py` | `filter_effect.csv`: the J wave and what each software filter does to the QRS | the 13 recordings of at least 60 s with a clear beat and an ECG SNR above 0 dB |
| Section 5.4 | `scripts/bench_recordings.py` | `bench_recordings.json`: the six bench recordings on human skin | bench |
| Section 5.5 | `scripts/hr_agreement.py` | `hr_agreement.png`: PPG against ECG heart rate (Bland-Altman) | 14: usable PPG and a clear ECG |
| Section 5.5 | `scripts/red_ir_ratio.py` | `red_ir_ratio.csv`: perfusion index and red-to-infrared ratio | usable PPG and a clear ECG |
| Section 5.6 | `thesis/temperature_stability.py` | scatter, drift and longest unchanged run of the skin temperature (printed) | all 20 and the bench |
| Section 5.6 | `scripts/r_and_breathing.py` | R height against the breathing rate, Spearman correlation per run (printed) | the 4 runs with a usable PPG that reached 4 % |
| Sections 5.3, 5.5, 5.6 | `scripts/text_numbers.py` | the numbers of the text that no figure or table gives: PPG clock, R marks on J, breathing estimators, the ECG chip's beat detector, optical pulse and green channel (printed) | all 5 runs |

`FILE`, at the top of `mpcb/recording.py`, is the reference recording: 22 Oct, 14:54:30 (Mouse 1, 30 g,
run 1). Any recording can be read with `Recording("data/.../file.csv")`.

## The mpcb package

| Module | What it holds |
|---|---|
| `mpcb/recording.py` | `Recording`: one recording read from its CSV file (ECG in µV, PPG in nA, skin temperature, notes), with methods to filter it, measure it and check its quality |
| `mpcb/filters.py` | every filter and its setting |
| `mpcb/analysis.py` | R waves, heart rate from the ECG and the PPG, breathing rate, averaged beat and pulse, perfusion index, SNR, HRV |
| `mpcb/sessions.py` | `Session`: all recordings of one isoflurane session on one clock, the dose from the notes, the vitals every 10 s |
| `mpcb/stats.py` | mean ± SD per dose and per mouse, median (IQR) |
| `mpcb/plotting.py` | the figure style, panel letters and saving |

Every function starts with a description of what it does and how; `help()` shows it, for example
`help(filters.ecg_highpass)`.

## Recordings

The isoflurane runs of 8, 20, 22 and 26 Oct 2026 (22 Oct holds two mice, 30 g and 25 g), and the six bench
recordings on human skin of July to September (`data/human_bench.zip`). Which recordings and signals are
used, and why, is in `METHODS.md`. One file, `mice_anest_20261022_153705.csv` (11 s at 256 samples per second, recorded by
mistake), is left out of every analysis (`EXCLUDED` in `mpcb/recording.py`).
