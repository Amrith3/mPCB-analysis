# mPCB analysis

Python code for the ECG, PPG and skin temperature recorded with the mouse sensor board. It reads the
recordings, filters them, finds the heartbeats and breaths, checks the signal quality, follows the vital
signs through the isoflurane doses and makes the figures of the results report.

## Folders

| Folder or file | What it is |
|---|---|
| `walkthrough.ipynb` | Start here: the whole analysis step by step, with explanations and figures |
| `mpcb/` | The shared code that reads, filters and measures the recordings; the notebook and every script use it |
| `scripts/` | Scripts for the signal analysis: filter steps, mains notches, PPG, signal quality, PPG against ECG, checks |
| `isoflurane/` | Scripts for the isoflurane dose analysis, with its own README |
| `report/` | Scripts for the graphs and t-tests of the results report |
| `thesis/` | Scripts for the figures of the Master's thesis, and the setup photo they use |
| `early/` | Scripts for the development recordings of July to September (human bench and the electrode trials); they need that folder of recordings, which is not in `data/` |
| `data/` | The recordings, one zip per session, unzipped the first time they are used |
| `outputs/` | Every figure and table the scripts make; created when a script runs, not kept in git |
| `METHODS.md` | How each filter and measurement works, how the methods were checked, and the sources |
| `requirements.txt` | The package versions the results were made with |

## Running it

Python 3.13 and VS Code with its Python and Jupyter extensions are needed.

1. Open this folder in VS Code (File, Open Folder).
2. Open a terminal (Terminal, New Terminal) and install the packages once:

   ```
   py -3.13 -m pip install -r requirements.txt
   ```

3. Open `walkthrough.ipynb`, choose Python 3.13 as the kernel (top right) and click Run All.

A script is run in the terminal from this folder, for example:

```
py -3.13 scripts/checks.py
```

`checks.py` tries every method on made-up signals with a known answer and ends with "all checks passed".

| Script | What it saves in `outputs/` | Recordings |
|---|---|---|
| `scripts/ecg_filter_steps.py` | `ecg_filter_steps.png`: the ECG after each filter step | `FILE` |
| `scripts/notch_differences.py` | `notch_differences.png`: the mains and the ECG each notch removes | `FILE` |
| `scripts/ecg_frequency_ranges.py` | `ecg_frequency_ranges.png`: the ECG's frequency bands as a range chart, against the band our board records, with the uses each band serves; `ecg_applications.png`: which uses of the mouse ECG our board can serve (yes / possible / limited / no), from our data and published studies (run `isoflurane/table.py` first); `ecg_frequency_and_applications.png`/`.pdf`: both in one file | the 3 dose runs, every session |
| `scripts/ppg_vitals.py` | `ppg_vitals.png`: the PPG after each filter step, and the vitals every 30 s | `FILE` |
| `scripts/quality.py` | `quality.csv`: the signal quality of every recording | all 21 |
| `scripts/hr_agreement.py` | `hr_agreement.png`: PPG against ECG heart rate (Bland-Altman) | 14: usable PPG and a clear ECG |
| `scripts/checks.py` | nothing, it prints its results | made-up signals, 22 Oct 14:54:30 for real noise |
| `scripts/filter_effect.py` | `filter_effect.csv`: the averaged beat's J wave and what each software high-pass and low-pass does to the QRS | the recordings since 24 Sep |
| `scripts/red_ir_ratio.py` | `red_ir_ratio.csv`: perfusion index and red-to-infrared ratio per recording | usable PPG and a clear ECG |
| `scripts/simultaneous.py` | `simultaneous.png`: ECG and PPG at the same time, the pulse averaged on the R waves | `FILE` |
| `isoflurane/timeline.py` | `isoflurane/timeline.png`: one session over time | 26 Oct |
| `isoflurane/doses.py` | `isoflurane/doses.png`: averaged beat, pulse and breathing at each dose | 26 Oct |
| `isoflurane/table.py` | `isoflurane/*.csv`: the values at each dose | 3 runs, 14 recordings |
| `isoflurane/timeline_continuous.py` | `isoflurane/timeline_continuous.png`: one session over time as continuous curves | 26 Oct |
| `report/figures.py` | `report/*.png`: the graphs of the results report | `FILE`, 26 Oct, the 3 dose runs |
| `report/statistics.py` | `report/t_tests.csv`: t-tests against published values (run `isoflurane/table.py` first) | the 3 dose runs |
| `thesis/fig_system_overview.py` | `thesis/system_overview.png`: the setup photo and 4 s of each signal stage | `FILE` |
| `thesis/temperature_stability.py` | nothing, it prints the scatter, drift and longest unchanged run of the skin temperature per recording | 21 isoflurane recordings and the 6 human bench recordings (folder as argument) |
| `thesis/fig_analysis_steps.py` | `thesis/analysis_steps.png`: flow chart of the offline analysis | none |
| `thesis/fig_electrode_types.py` | `thesis/electrode_types.png`: gelled electrodes against copper plates | 22 and 26 Oct, 30 g |
| `thesis/fig_ecg_spectrum_filters.py` | `thesis/ecg_spectrum_filters.png`: the ECG spectrum after each filter | `FILE` |
| `thesis/fig_ppg_heart_breath.py` | `thesis/ppg_heart_breath.png`: PPG heartbeats, breathing, spectrum and pulse on the R waves | `FILE` |
| `thesis/fig_ppg_pulse_doses.py` | `thesis/ppg_pulse_doses.png`: the averaged PPG pulse at each dose | 26 Oct |
| `thesis/fig_skin_temperature.py` | `thesis/skin_temperature.png`: the dose and the skin temperature over a run | 26 Oct |
| `thesis/fig_breathing_heart_rate.py` | `thesis/breathing_heart_rate.png`: breathing and heart rate as the dose changes | 26 Oct, the 3 dose runs |
| `thesis/fig_pq_and_rj.py` | `thesis/pq_every_beat.png`, `thesis/r_vs_j.png`: PQ and (R - S)/(J - S) of every beat (uses `thesis/pq_every_beat.py`) | 26 Oct |
| `early/early_recordings.py` | `early/early_results.json`: the development recordings measured with the same definitions | development folder (argument) |
| `early/thesis_figures.py` | `early/*.png`: human bench, electrode trials, breathing harmonics, averages on random times | development folder (argument) |
| `early/ecg_example.py` | `early/OUT.png`: one ECG recording as four panels (call for the thesis figure in its docstring) | any file (argument) |

`FILE`, at the top of `mpcb/recording.py`, is the recording the single-recording scripts use: 22 Oct,
14:54:30 (Mouse 1, 30 g). In the notebook any recording can be read with
`Recording("data/.../file.csv")`.

## The mpcb package

| Module | What it holds |
|---|---|
| `mpcb/recording.py` | `Recording`: one recording read from its CSV file (ECG in µV, PPG in nA, skin temperature, notes), with methods to filter it, measure it and check its quality |
| `mpcb/filters.py` | every filter and its setting |
| `mpcb/analysis.py` | R waves, heart rate from the ECG and the PPG, breathing rate, averaged beat and pulse, perfusion index, SNR, HRV |
| `mpcb/sessions.py` | `Session`: all recordings of one isoflurane session on one clock, the dose from the notes, the vitals every 10 s |
| `mpcb/stats.py` | mean ± SD, median (IQR), t-tests against published values |
| `mpcb/plotting.py` | the figure style and the panels of the filter figures |

Every function starts with a description of what it does and how; `help()` shows it, for example
`help(filters.ecg_highpass)`.

## Recordings

The recordings since 24 Sep 2026: 8, 20, 22 and 26 Oct (22 Oct holds two mice, 30 g and 25 g). Which
recordings and signals are used, and why, is in `METHODS.md`.
