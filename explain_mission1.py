"""Which channels drive the 30-minute XGBoost alarms? SHAP values for the alarms that caught anomalies and, for
comparison, for a random sample of false alarms from the same test block."""

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

from clean_mission1 import DATA_DIR, OUT_DIR, load_cleaned
from evaluate_mission1 import BLOCK, STEP, threshold_for_far
from features_mission1 import load_training_table, window_features
from label_mission1 import WINDOW, folds, load_labels
from models_mission1 import PARAMS, full_length

H, FAR = 30, 1
N_FALSE = 200  # false-alarm blocks sampled per test block


def features_at(times):
    """Features at a few scattered times (loads one hour of telemetry before each)."""
    rows = []
    for t in times:
        x = load_cleaned(t - WINDOW, t)
        rows.append(window_features(x).loc[[t]])
    return pd.concat(rows)


def channel_shap(model, X):
    """SHAP values in log-odds, summed over each channel's six features (time x channel)."""
    s = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    return pd.DataFrame(s, index=X.index, columns=X.columns.str.rsplit('_', n=1).str[0]).T.groupby(level=0).sum().T


def explain():
    """Returns (catches, shap_catches, shap_false): one row per caught anomaly, and SHAP by channel at the first
    alarm of each catch and of each sampled false-alarm block."""
    labels, train_X = load_labels(), load_training_table()
    pe = pd.read_csv('results/xgboost_per_event.csv').query(
        'model == "xgboost" and horizon == @H and far_target == @FAR and caught')
    affected = pd.read_csv(f'{DATA_DIR}/labels.csv').groupby('ID').Channel.unique()
    rng = np.random.default_rng(0)
    catches, shap_c, shap_f = [], [], []
    for fold in folds():
        caught = pe[pe.fold == fold['name']]
        if caught.empty:
            continue
        X = train_X.loc[fold['train'][0]:fold['train'][1]]
        model = XGBClassifier(**PARAMS).fit(X, labels[f'y_{H}'].reindex(X.index))
        s = pd.read_parquet(f'{OUT_DIR}/scores/{fold["name"]}.parquet')[f'xgboost_{H}']
        threshold = threshold_for_far(full_length(s, labels), labels, fold['calib'], H, FAR)
        test = labels.loc[fold['test'][0]:fold['test'][1] - STEP].assign(score=s)
        alarms = test[test.valid & (test.score >= threshold)]
        hits = alarms[alarms.minutes_to_onset <= H]
        block = alarms.index.floor(BLOCK)
        false = alarms[~block.isin(hits.index.floor(BLOCK))]
        first_false = false.index.to_series().groupby(false.index.floor(BLOCK)).min()
        first_false = first_false.sample(min(N_FALSE, len(first_false)), random_state=int(rng.integers(1e6)))

        times = [hits.index[hits.next_id == e][0] for e in caught.ID]
        Xc, Xf = features_at(times), features_at(sorted(first_false))
        gap = np.abs(model.predict_proba(Xc)[:, 1] - s.loc[times].to_numpy()).max()
        print(f'{fold["name"]}: threshold {threshold:.4f}, retrained vs saved score max gap {gap:.1e}, '
              f'{len(first_false)} false-alarm blocks sampled', flush=True)
        sc = channel_shap(model, Xc)
        sc.index = pd.Index(caught.ID, name='ID')
        shap_c.append(sc)
        shap_f.append(channel_shap(model, Xf).assign(fold=fold['name']))
        for e, t in zip(caught.itertuples(), times):
            top = sc.loc[e.ID].nlargest(5)
            near = test[(test.next_id == e.ID) & (test.minutes_to_onset <= H) & test.valid]
            catches.append({'ID': e.ID, 'Class': e.Class, 'fold': e.fold, 'first_alarm': t, 'lead_min': e.lead_min,
                            'score': s[t], 'threshold': threshold,
                            'share_of_window_alarming': (near.score >= threshold).mean(),
                            'top_channels': ', '.join(f'{c.replace("channel_", "")} ({v:+.2f})' for c, v in top.items()),
                            'top5_labeled_affected': sum(c in set(affected[e.ID]) for c in top.index),
                            'n_affected': len(affected[e.ID])})
    return pd.DataFrame(catches).set_index('ID'), pd.concat(shap_c), pd.concat(shap_f)


if __name__ == '__main__':
    catches, sc, sf = explain()
    pd.set_option('display.width', 250, 'display.max_colwidth', 120)
    print(catches.to_string())
    print('\nFalse alarms: share where each channel is in the top 5')
    for name, g in sf.groupby('fold'):
        top = g.drop(columns='fold').rank(axis=1, ascending=False) <= 5
        print(name, top.mean().nlargest(10).round(2).to_dict())
