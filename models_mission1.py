"""Train and score Mission 1 models fold by fold: one XGBoost model per horizon and a label-free deviation detector."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from evaluate_mission1 import evaluate
from features_mission1 import iter_features
from label_mission1 import HORIZONS, folds

# Fixed in advance: the calibration years hold too few anomalies to tune on.
PARAMS = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.5,
              tree_method='hist', n_jobs=-1, random_state=0)


def deviation(f, scale):
    """Largest current deviation of any channel from its own 60-min mean, in training standard deviations."""
    return (f.filter(like='_dev60').abs() / scale).max(axis=1)


def full_length(s, labels):
    out = np.full(len(labels), np.nan, np.float32)
    lo = labels.index.searchsorted(s.index[0])
    out[lo:lo + len(s)] = s.to_numpy()
    return out


def run(labels, events, train_X, score_dir=None):
    """Fit on each fold's training rows, score every step of its calibration and test years, and evaluate.
    Returns {model: (per_event, summary)} over all folds."""
    out = {'xgboost': ([], []), 'deviation': ([], [])}
    for fold in folds():
        X = train_X.loc[fold['train'][0]:fold['train'][1]]
        models = {h: XGBClassifier(**PARAMS).fit(X, labels[f'y_{h}'].reindex(X.index)) for h in HORIZONS}
        scale = X.filter(like='_dev60').std().replace(0, np.nan)
        scored = pd.concat(
            pd.DataFrame({**{f'xgboost_{h}': m.predict_proba(f)[:, 1] for h, m in models.items()},
                          'deviation': deviation(f, scale)}, index=f.index)
            for f in iter_features(fold['calib'][0], fold['test'][1]))
        if score_dir:
            scored.to_parquet(f'{score_dir}/{fold["name"]}.parquet')

        runs = [('xgboost', f'xgboost_{h}', [h]) for h in HORIZONS] + [('deviation', 'deviation', HORIZONS)]
        for model, column, horizons in runs:
            e, s = evaluate(full_length(scored[column], labels), labels, events, fold, horizons=horizons)
            out[model][0].append(e)
            out[model][1].append(s)
        print(fold['name'], 'done', flush=True)
    return {m: (pd.concat(e), pd.concat(s)) for m, (e, s) in out.items()}
