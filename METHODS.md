# Methods

How each filter and measurement in `mpcb/` works, how the methods were checked, and the sources. How to
run the code is in `README.md`; the isoflurane dose analysis is described at the top of `isoflurane/table.py`.

## Filters

| Filter | Setting | Purpose |
|---|---|---|
| ECG high-pass | 3 Hz, Butterworth 4 | removes drift and most of the breathing |
| Mains notches | 50 and 150 Hz, Q 30 | the only mains lines worth removing (below) |
| ECG low-pass | none of its own | the chip's 153.6 Hz is enough; a 150 Hz one would take 2.4-13 % of the QRS (median 8 %, `scripts/filter_effect.py`) |
| PPG low-pass | 32 Hz, Butterworth 4 | removes noise above the pulse |
| PPG heart band | 4-11 Hz, Butterworth 2 | 240-660 per minute |
| PPG breathing band | 0.15-3.5 Hz, Butterworth 2 | 9-210 per minute |

All filters run forwards and backwards: nothing moves in time, and -6 dB is left at a cut-off.
Notches at or above half the sampling rate are left out.

### Mains notches

A notch removes the ECG at its frequency too, so it is worth using only where
the mains is much larger. Median of the 19 recordings since 24 Sep without the heating pad
(`scripts/notch_differences.py`; the ECG removed is measured with the mains fitted out, which itself costs
1-2 % of the QRS):

| Notch | Mains removed | ECG removed | QRS change | Used |
|---|---|---|---|---|
| 50 Hz | 253 µV RMS | 8 µV RMS | -0.9 % | yes |
| 100 Hz | 12 µV RMS | 16 µV RMS | -4.9 % | no: removes more ECG than mains |
| 150 Hz | 72 µV RMS | 18 µV RMS | -2.7 % | yes |
| 200 Hz | 0.8 µV RMS | 0.8 µV RMS | -0.2 % | no: nothing to remove |
| 250 Hz | 0.6 µV RMS | 0.6 µV RMS | -0.2 % | no: mostly removed by the chip's low-pass |

With the heating pad on AC, mains above 256 Hz folds back to 12, 38, 62, 112, 162 and 212 Hz,
where no notch reaches.

## Methods

| Measure | How |
|---|---|
| R waves | in the 20-90 Hz band with all mains notched: peaks above 0.3 x the typical tall peak, at least 0.6 x the beat interval apart (skips the T wave); the beat interval from the band's autocorrelation, 80-300 ms; worked out per 30 s, as the rate changes by up to a third within a recording |
| Clear beat | the beat interval repeats clearly (autocorrelation peak at least 0.5); 0 pieces means no heartbeat (open leads, mains, human recordings) and the rate printed is noise |
| R peak | the earliest peak at least 0.6 x the tallest from 20 ms before to 5 ms after, on the high-passed ECG, so a J wave taller than R is not taken |
| R times | each QRS matched to the averaged beat of its 30 s and read between samples, within 0.1 ms; a mark on J (32 % of the marks at 4 % isoflurane in Mouse 1, run 2, `scripts/text_numbers.py`) no longer moves it |
| Heart rate | 60 / R-R |
| Averaged beat | median of the beats lined up on R, -100 to +100 ms; QRS = highest minus lowest point from -15 to +25 ms |
| HRV | SDNN and RMSSD of the normal R-R in 30 s; normal = within 5 robust SDs of the median, at least 2 samples and at most 20 % from it |
| HRV floor | what a perfectly regular heart reads with the recording's noise: RMSSD 0.11-0.39 ms, SDNN 0.07-0.22 ms here; a value near it is mostly noise |
| SNR | beats lined up on their own R times (between samples); their average is the signal, what each beat differs from it the noise; 10 x log10 of the power ratio |
| PPG spectral SNR | without the ECG: the power at the strongest heart-band frequency and its 2nd and 3rd harmonics against the median noise floor from 4 to 25 Hz (Serri Mazandarani, 2025, Eq. 25) |
| PPG heart rate | the strongest Welch peak in the heart band; breathing harmonics can take its place |
| Breathing rate | the shortest autocorrelation peak at least 0.8 x the best, clear if the best is at least 0.5; a breath with two humps counts once |
| Perfusion index | peak to peak of the pulse averaged on the R waves, in % of the light level |
| PPG clock | PPG samples counted per ECG second; the PPG chip runs 0.15-0.35 % fast, anything else means lost samples |
| Data loss | a time step longer than 1.5 samples; without a gap, lost samples move the mains above 50 Hz (1 in 91 gives 50.56 Hz) |
| Clipping | ECG samples at the end of the chip's range (±131071) |

### HRV

SDNN holds all of the variability, a drifting heart rate too; RMSSD the beat-to-beat
part. Both are smaller over shorter stretches and at faster heart rates, so only 30 s values are
compared, and part of a change with the dose is the change of heart rate. `scripts/quality.py` gives the
median (IQR) of each recording's 30 s pieces; per dose they are in `isoflurane/`.

### SNR

What the recordings reach and what is enough (`scripts/checks.py` with real noise made larger, `scripts/hr_agreement.py`):

| ECG | SNR | Beats found | Extra beats |
|---|---|---|---|
| chip's own noise, 0.82 µV RMS | would allow 35-45 dB | | |
| recordings since 20 Oct | 6-15 dB | | |
| 8 Oct (mains 79-100 % of the ECG), 22 Oct 15:51 (heating pad on AC) | below 0 dB | | |
| real noise of 22 Oct, as recorded | 13 dB | 99.9 % | 0.4 % |
| the same noise x2 | 7 dB | 97 % | 3.5 % |
| the same noise x3 | 4 dB | 95 % | 6.8 % |

The heart rate stays right in all three (the R-R rules drop the extra beats). The PPG heart
rate is within 5 % of the ECG's in 117 of 118 pieces with a PPG SNR above -5 dB, and in 51 of 88
below.

The PPG spectral SNR (`scripts/quality.py`) reads 15-24 dB for Mouse 1 on 22 Oct, where the strongest
heart-band frequency is the heartbeat in 55 of 56 pieces. On 26 Oct it is not the heartbeat in 18 of 58
pieces (`scripts/hr_agreement.py`), so there only the SNR on the R waves describes the pulse.

## Checks

| What is checked | How | Result |
|---|---|---|
| each method on a signal with a known answer | `scripts/checks.py`: made-up signals for the SNR, R waves, R times, HRV and its floor, mains fit, breathing rate, wave boundaries and dose notes | SNR within 0.1 dB at 3, -7 and -17 dB, also for sharp beats between samples; spectral PPG SNR within 0.4 dB at 5 and -5.5 dB; R times within 0.1 ms, also with 40 % of the marks on the J wave; wave boundaries within 0.3 ms; ends with "all checks passed" |
| R waves in real noise | `scripts/checks.py`: the noise of 22 Oct 14:54:30 as recorded, x2 and x3 | 99.9, 97 and 95 % of the beats found; heart rate right in all three |
| ECG heart rate against a second sensor | `scripts/hr_agreement.py`: the PPG heart rate of each 30 s piece | within 5 % in 82 % of the pieces, and in 117 of 118 with a PPG SNR above -5 dB |
| ECG heart rate against the ECG chip's own R-R detector | `scripts/text_numbers.py`: the `rtor_ms` column, 60000 / median chip R-R in every 10 s step | within 5 % in 94 and 97 % of the steps on 20 Oct and for the 25 g mouse on 22 Oct; 46-69 % in the other runs, where the chip missed a median of 32-44 of 48-68 beats in a failed step; where the two differ and the PPG heart rate matches one, it matches this heart rate in 88 of 93 steps |
| breathing rate by a second method | `scripts/text_numbers.py`: the strongest frequency of the breathing band (Welch) against the autocorrelation | within 10 % in 89-98 % of the steps |
| lost and clipped samples | `scripts/quality.py` (`Recording.lost_samples`, `mains_hz`, `clipped`) | no lost samples in any of the 21 recordings; at most 0.15 % of the ECG clipped |

Not checked:

| What | Why |
|---|---|
| breathing rate against a count | no independent count, apart from a few breath counts in the notes |
| skin temperature against a thermometer | no reference probe was used; the readings are stable to about 0.01 °C from one to the next (`thesis/temperature_stability.py`) |
| SpO2 | not worked out: no calibration for this sensor |
| differences between animals | 2 mice in 3 runs (the 30 g mouse on 22 and 26 Oct), so every result is within one animal |

## Figures

The panels of `outputs/hr_agreement.png`:

| Panel | Shows |
|---|---|
| A | ECG and PPG heart rate of each 30 s piece, in time order |
| B | PPG against ECG; on the line they agree |
| C | Bland-Altman: PPG - ECG against their mean; the bias (solid) and the limits of agreement, bias ± 1.96 SD (dashed) |

Where the PPG is wrong (38 of 206 pieces) it reads low in all but one, and in 13 it is twice the
breathing rate: at 1 % isoflurane the mouse breathes about 200 times a minute, and the second harmonic of
the breath falls in the heart band.

## Recordings used

| Used | When |
|---|---|
| the recording | it has a settings line (first line, starting with `#`); the six bench recordings on human skin are the exception: three are older than the settings line and are read by `scripts/bench_recordings.py` |
| the PPG | the settings line gives its range (`adc_range`), IR at least 150 nA (on the skin), not clipped for most of the recording |
| SpO2 | never: its constants A and B have no calibration for this sensor |

## Sources

- Bhadouria VS et al. (2025) Signal Image Video Process 19:231, p. 5: mouse heart rate as the
  highest Welch peak in 4-11 Hz.
- Oliveira RG et al. (2022) Sensors 22:4264, p. 6: mouse breathing band 0.5-3.5 Hz.
- Serri Mazandarani M (2025) Photoplethysmography systems for vital signs monitoring in humans and
  small animal models, thesis, Université Laval: PPG low-pass 32 Hz on human finger PPG (pp. 70 and
  73); PPG SNR as the power at the pulse rate and its harmonics against the noise (pp. 67-68);
  28.5 dB for a heart rate within 1 per minute (p. 24); a clear mouse PPG above 10 dB (p. 89).
- Analog Devices, MAX30003 datasheet, p. 3: input-referred noise 0.82 µV RMS (0.05-150 Hz).
- Shaffer F, Ginsberg JP (2017) Front Public Health 5:258: SDNN and RMSSD (pp. 2 and 4); a faster
  heart rate lowers the HRV (p. 8); shorter recordings give smaller values (p. 13).
