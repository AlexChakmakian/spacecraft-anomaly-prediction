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

`01_` and `02_` are exploratory plots of raw telemetry around anomalies.

## Modules

- `clean_mission1.py`: grid alignment, `load_cleaned()`
- `label_mission1.py`: labels, validity, expanding-window folds (train → calibration year → 2-year test block)
- `features_mission1.py`: per-channel summaries of the last 5 and 60 minutes
- `models_mission1.py`: trains and scores models fold by fold
- `evaluate_mission1.py`: thresholds for a target false-alarm rate, event-level recall and lead time,
  bootstrap and paired-bootstrap intervals
