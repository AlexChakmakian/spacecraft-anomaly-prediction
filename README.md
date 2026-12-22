# Early prediction of spacecraft telemetry anomalies (ESA Mission 1)

How far in advance can anomalies be predicted from telemetry at a controlled false-alarm rate, per anomaly class,
and how much of that signal do different models capture? Horizons: 5, 15 and 30 minutes.

## Setup

Python 3.13. `pip install -r requirements.txt`

Download the [ESA Anomaly Dataset](https://doi.org/10.5281/zenodo.15237121) and unpack Mission 1 into
`ESA-Mission1/` (with `channels/`, `labels.csv`, `anomaly_types.csv`, `channels.csv`). Generated data goes to
`cleaned/mission1_30s/`; both folders are git-ignored.

## Run order

| Step | What it does | Time |
|---|---|---|
| `python clean_mission1.py` | Aligns all 76 channels onto one 30s grid (last-value hold), one parquet per year | |
| `python label_mission1.py` | Labels every grid time for each horizon, marks valid times, writes `events.csv` | <1 min |
| `python features_mission1.py` | Builds the training feature table (optional; notebook 06 builds it if missing) | ~4 min |
| `03_clean_mission1.ipynb` | Checks the cleaned data | |
| `04_label_mission1.ipynb` | Checks labels against the event table; anomalies per fold and class | |
| `05_random_baseline.ipynb` | No-skill baseline → `results/random_baseline.csv` | |
| `06_xgboost_baseline.ipynb` | XGBoost and a label-free deviation detector → `results/xgboost_*.csv` | ~7 min |
| `07_onset_shift.ipynb` | Retrains with onsets moved 5 and 10 min earlier: prediction or late labels? | ~25 min |
| `python significance_mission1.py` | Are XGBoost's catches better than luck? Fair comparison with the deviation detector | ~1 min |
| `08_explain_catches.ipynb` | SHAP and plots for the 30-minute catches | ~3 min |
| `python temporal_mission1.py` | Trains the causal 1D-CNN (4 folds x 3 seeds, CPU) | 1.5-3 h |
| `09_temporal_cnn.ipynb` | Scores the CNN the same way as XGBoost | ~3 min |
| `python recalibration_mission1.py` | Monthly threshold resets, per-class luck tests, power | ~3 min |
| `python temporal_mission1.py --hide-counters` | Experiment 1: CNN without counter levels | ~1.7 h |
| `python history_mission1.py` | Experiment 2: XGBoost with longer history, and with cross-channel features | ~35 min |
| `python experiments_mission1.py` | Scores the planned experiments → `results/experiments*.csv` | ~5 min |

`01_` and `02_` are exploratory plots of raw telemetry around anomalies.

## Modules

- `clean_mission1.py`: grid alignment, `load_cleaned()`
- `label_mission1.py`: labels, validity, expanding-window folds (train → calibration year → 2-year test block)
- `features_mission1.py`: per-channel summaries of the last 5 and 60 minutes
- `models_mission1.py`: trains and scores models fold by fold
- `evaluate_mission1.py`: thresholds for a target false-alarm rate, event-level recall and lead time,
  bootstrap and paired-bootstrap intervals
- `significance_mission1.py`: luck test (a model's own alarms moved to random times) and model comparison at equal
  false alarms
- `explain_mission1.py`: SHAP values by channel for the 30-minute catches and for sampled false alarms
- `temporal_mission1.py`: causal 1D-CNN, trained and scored on the same folds

## Findings so far

57 test anomalies, target of 1 false alarm per day. Adjusted p-values account for testing 12 settings per model.

- **5 min:** XGBoost catches 6 (0.5 expected by luck, adjusted p < 0.001), but only about 1.5 minutes before the labeled
  start, and none once the last 5 minutes are hidden. Not usable warning.
- **30 min:** XGBoost catches 5 (1.9 expected, p = 0.04, adjusted p = 0.15). Suggestive, not significant. SHAP shows no
  pattern shared by the catches.
- **CNN:** about 16 false alarms per day at 30 min instead of 1, so unusable at a fixed threshold. At equal false alarms
  it catches 6 to XGBoost's 5; that comparison sets the CNN's threshold on the test years, so it is exploratory.
- **CNN without counter levels (experiment 1 in `EXPERIMENTS.md`):** channels 4-11 are counters that only increase, so
  in every test year they lie outside the training range. Hiding their level cuts false alarms from 16.0 to 4.0 per day
  (20.2 to 1.9 in 2008-09, 34.0 to 0.4 in 2010-11), but not in 2012-13 (9.7 to 9.9), and 2006-07 gets worse (0.6 to 3.9).
  It catches 9 (4.6 expected, p = 0.053). Both planned success criteria are missed.
- **More features (experiment 2), 30 min, XGBoost:** adding 2, 6 and 24 h history catches 1 (1.5 expected, p = 0.78);
  adding cross-channel features catches 4 (1.9 expected, p = 0.12). Neither meets the planned criteria or beats the
  original 5.
- **Monthly threshold resets (past 90 days):** the CNN drops from 16 to 4.7 false alarms per day, still above target.
  XGBoost stays near 1.5 and catches 4 (1.8 expected, p = 0.11).
- **Per class, 30 min, XGBoost:** class_7 4 of 23 (0.8 expected, adjusted p = 0.02), but 2 of 23 (p = 0.16) with monthly
  resets, so not robust. class_3 0 of 24.
- **Power:** 57 anomalies give an 80% chance of a significant single test if XGBoost truly warns of about 9% of them.
