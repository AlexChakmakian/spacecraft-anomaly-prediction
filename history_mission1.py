"""Experiment 2 in EXPERIMENTS.md: XGBoost with longer history (2a) and, separately, with cross-channel features (2b).

Same training rows, folds and model parameters as the original XGBoost. Row t uses only telemetry up to t.
"""

import os
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from clean_mission1 import GRID_END, GRID_START, OUT_DIR, load_cleaned
from features_mission1 import STEP, WINDOW, load_training_table, window_features
from label_mission1 import HORIZONS, folds, load_labels
from models_mission1 import PARAMS

HOURS = [2, 6, 24]
LONG_DIR, CROSS_DIR = f'{OUT_DIR}/scores_long', f'{OUT_DIR}/scores_cross'


def long_features(x):
    """Mean, spread and range of each channel over the last 2, 6 and 24 hours."""
    out = {}
    for h in HOURS:
        r = x.rolling(int(pd.Timedelta(hours=h) / STEP) + 1)
        out |= {f'mean{h}h': r.mean(), f'std{h}h': r.std(), f'range{h}h': r.max() - r.min()}
    out = pd.concat(out, axis=1).astype('float32')
    out.columns = [f'{ch}_{feat}' for feat, ch in out.columns]
    return out


def iter_months(start, end):
    """Yield (original features, long features) for times in [start, end), one calendar month at a time."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    past = pd.Timedelta(hours=max(HOURS))
    x = load_cleaned(max(start - past, pd.Timestamp(GRID_START)), end - STEP)
    edges = [start, *pd.date_range(start, end, freq='MS', inclusive='neither'), end]
    for a, b in zip(edges[:-1], edges[1:]):
        yield (window_features(x.loc[a - WINDOW:b - STEP]).loc[a:], long_features(x.loc[a - past:b - STEP]).loc[a:])


def cross_features(f, scale, groups):
    """Each channel's deviation from its 60-min mean minus the average deviation of the rest of its group."""
    z = f[scale.index] / scale
    out = {}
    for channels in groups:
        g = z[[f'{ch}_dev60' for ch in channels]]
        total, count = g.fillna(0).sum(axis=1), g.notna().sum(axis=1)
        for c in g:
            others = (total - g[c].fillna(0)) / (count - g[c].notna()).replace(0, np.nan)
            out[c.replace('_dev60', '_vs_group')] = g[c] - others
    return pd.DataFrame(out, index=f.index).astype('float32')


def main():
    for d in (LONG_DIR, CROSS_DIR):
        os.makedirs(d, exist_ok=True)
    labels = load_labels()
    base = load_training_table(labels)
    info = pd.read_csv('ESA-Mission1/channels.csv')
    used = {c.rsplit('_', 1)[0] for c in base}
    groups = [g for g in (c[c.isin(used)].tolist() for _, c in info.groupby('Group').Channel) if len(g) > 1]
    print(len(groups), 'groups,', sum(map(len, groups)), 'channels with cross-channel features', flush=True)

    t0, parts = time.time(), []
    for year in range(pd.Timestamp(GRID_START).year, pd.Timestamp(GRID_END).year):
        for _, f in iter_months(f'{year}-01-01', f'{year + 1}-01-01'):
            parts.append(f[f.index.isin(base.index)])
    long = pd.concat(parts)
    assert long.index.equals(base.index)
    print(f'long training features: {long.shape}, {time.time() - t0:.0f}s', flush=True)

    for fold in folds():
        t0 = time.time()
        X = base.loc[fold['train'][0]:fold['train'][1]]
        scale = X.filter(like='_dev60').std().replace(0, np.nan)
        tables = {LONG_DIR: pd.concat([X, long.loc[X.index]], axis=1),
                  CROSS_DIR: pd.concat([X, cross_features(X, scale, groups)], axis=1)}
        models = {d: {h: XGBClassifier(**PARAMS).fit(T, labels[f'y_{h}'].reindex(T.index)) for h in HORIZONS}
                  for d, T in tables.items()}
        print(fold['name'], {d.split('_')[-1]: T.shape for d, T in tables.items()}, f'fit {time.time() - t0:.0f}s',
              flush=True)
        scored = {d: [] for d in models}
        for f, f_long in iter_months(fold['calib'][0], fold['test'][1]):
            for d, extra in ((LONG_DIR, f_long), (CROSS_DIR, cross_features(f, scale, groups))):
                T = pd.concat([f, extra], axis=1)
                scored[d].append(pd.DataFrame({f'xgboost_{h}': m.predict_proba(T)[:, 1] for h, m in models[d].items()},
                                              index=T.index))
        for d, parts in scored.items():
            pd.concat(parts).to_parquet(f'{d}/{fold["name"]}.parquet')
        print(fold['name'], f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
