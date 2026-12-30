# µGLAD

Code for the paper "µGLAD: Integer-Only One-Class Anomaly Detection for Sensor
Streams and ECG on Microcontrollers" (submitted).

µGLAD is a one-class anomaly detector for small microcontrollers. It combines a
linear one-class SVM on random Fourier features with a LOF score on k-means
prototypes. Training runs in Python on a PC. Scoring and the stream update run in
integer-only C.

## Folders

- `python/` training, int8 model, baselines and experiments
- `embedded/` C scorer, C stream update and their tests
- `results/` CSV files behind the tables and figures, and the LaTeX tables

## Setup

    pip install -r requirements.txt

Run every script from inside `python/`.

## Data

The datasets are not included. Please also check their own licences.

| Dataset | How to get it |
|---|---|
| Synthetic vibration | generated in `data.py` |
| UCI AI4I 2020 | downloaded on first use |
| NAB (machine and ambient temperature) | downloaded on first use |
| MIT-BIH Arrhythmia Database | downloaded from PhysioNet on first use (`wfdb`) |
| CWRU bearings | features are in `results/cwru_features.csv`; delete the file and run `cwru_features.py` to rebuild it |

`results/mitdb213_strip.csv` is a short part of MIT-BIH record 213, used for one figure.

## Experiments

| Script | Output |
|---|---|
| `run_comparison.py` | main comparison and paired tests |
| `run_calibration.py` | false-alarm rate, cross-fitted calibration |
| `run_cwru.py`, then `run_cwru_tiebreak.py` | CWRU per load, ablation |
| `run_adaptation.py`, `run_adaptation_gated.py` | load change, faults in the stream, C test data |
| `run_drift.py` | synthetic drift |
| `run_global_local.py` | constructed anomalies |
| `run_ecg_records.py` | ECG per patient |
| `run_sensitivity.py` | parameter sensitivity |
| `make_tables.py` | LaTeX tables from the CSV files |
| `make_figures.py`, `make_figures_rates.py` | figures (in `figures/`) |

The main comparison uses seeds 0 to 4. k-means results can change in the third
decimal between scikit-learn versions.

## C code

    cd embedded
    make test

or without make:

    gcc -std=c99 -O2 -I. -Isynthetic uglad.c test_main.c -o scorer_test
    gcc -std=c99 -O2 -I. -Icwru uglad.c uglad_stream.c stream_test.c -o stream_test

`scorer_test` checks 64 test vectors against Python. `stream_test` checks the
stream update on the CWRU load change. `gen_c_model.py` exports the synthetic
model and its test vectors.

`m4_bench/` has the Cortex-M4/M0 instruction count programs (Arm GCC and QEMU).
`baseline_sizes/` has the small C scorers used to measure baseline flash size.

## Licence

MIT, see `LICENSE`.
