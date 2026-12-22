# Planned follow-up experiments

Written on 21 Dec 2026, before running any of them. The 57 test anomalies have been used many times already, so all
results here are exploratory. Every result is reported, whatever it shows.

## Shared rules

- Same folds, labels, valid times and false-alarm scoring as before. Existing results are not overwritten.
- Main test: 30 min horizon, target of 1 false alarm per day, threshold from the calibration year.
- p-values come from the luck test (own alarms moved to random times), Holm-adjusted over the four main tests (1, 2a, 2b, 3).
- **Success:** adjusted p < 0.05 and at most 2 actual false alarms per day.
- Monthly threshold resets (past 90 days), other horizons and targets, and per-class results are secondary.
- No setting is chosen using 2006-2013. Each final version is run once on those years.

## 1. CNN without counter levels

- **Question:** do counters that only increase cause the CNN's false alarms?
- **Change:** hide the level of every channel that never decreases in 2000-2004 (channels 4-11); keep their changes.
  Everything else stays the same: network, 3 seeds, 8 epochs, 60 minutes of input.
- **Read-out:** false alarms per day in each test block against the original CNN (0.6, 20.2, 34.0, 9.7), then the main test.

## 2. More history and cross-channel features (XGBoost, unchanged parameters)

- **2a. Longer history:** add each channel's mean, spread and range over the last 2, 6 and 24 hours, all in one model, so no
  window has to be picked.
- **2b. Cross-channel:** to the original features only, add each channel's deviation from its 60-minute mean minus the
  average deviation of the other channels in its group, in training standard deviations.

## 3. One small pretrained model (Chronos, frozen)

- **Question:** are forecast errors of a pretrained model an earlier warning than our own features?
- **Before scoring:** check the training data of the chosen version for overlap with ESA data, and time it on this CPU.
  If a full run is not practical, stop and report that.
- The forecast setup is added here after the speed check and before any anomaly score is looked at.
