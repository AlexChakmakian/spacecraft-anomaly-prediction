"""Are a model's catches better than luck, and better than another model that raises as many false alarms?

shift_test: slide each test block's alarms by a random amount (circularly, over valid times) and recount catches.
This keeps the actual alarm rate and clumping but breaks any link to the anomalies. The same-hour version takes as
chance level how often the same clock window on other days holds an alarm.
matched_comparison: recount a second model's catches at the first model's actual number of test false alarms.
Both use saved scores, one parquet per fold. Thresholds come from the calibration year, as in the main evaluation.
"""

import numpy as np
import pandas as pd

from clean_mission1 import OUT_DIR
from evaluate_mission1 import FAR_TARGETS, score_period, threshold_for_far
from label_mission1 import HORIZONS, folds, load_labels
from models_mission1 import full_length

N = 20000
DAY = 2880  # 30s steps
SCORE_DIR = f'{OUT_DIR}/scores'


def load_events_table():
    return pd.read_csv(f'{OUT_DIR}/events.csv', parse_dates=['onset', 'end']).set_index('ID')


def fold_scores(score_dir, fold, column, labels):
    s = pd.read_parquet(f'{score_dir}/{fold["name"]}.parquet', columns=[column])[column]
    return full_length(s, labels)


def window_has_alarm(cum, start, length):
    return cum[start + length] - cum[start] > 0


def p_value(null, obs):
    return (1 + (null >= obs).sum()) / (1 + len(null))


def shift_test(labels, events, model='xgboost', score_dir=SCORE_DIR, horizons=HORIZONS, seed=0):
    """One row per (horizon, target): catches, chance level and p-values, with actual test false alarms per day."""
    rng = np.random.default_rng(seed)
    keys = [(h, far) for h in horizons for far in FAR_TARGETS]
    observed, false_alarms = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    shifted = {k: np.zeros(N, int) for k in keys}
    same_hour = {k: np.zeros(N, int) for k in keys}
    days = n_events = 0

    for fold in folds():
        lo, hi = labels.index.searchsorted(fold['test'][0]), labels.index.searchsorted(fold['test'][1])
        lab = labels.iloc[lo:hi]
        valid = lab.valid.to_numpy()
        n = int(valid.sum())
        days += n / DAY
        rank = np.concatenate([[0], np.cumsum(valid)])
        minutes, ids = lab.minutes_to_onset.to_numpy(), lab.next_id.astype(object).to_numpy()
        in_test = events[(events.Category == 'Anomaly') & events.onset.between(*fold['test'], inclusive='left')]
        n_events += int((in_test.valid_pos_30 > 0).sum())
        shifts = rng.integers(0, n, N)  # shared across settings so the family-wide test keeps their correlation

        for h in horizons:
            s_full = fold_scores(score_dir, fold, f'{model}_{h}', labels)
            near = np.flatnonzero(valid & (minutes <= h))
            windows = [near[ids[near] == e] for e in in_test.index[in_test[f'valid_pos_{h}'] > 0]]
            for far in FAR_TARGETS:
                k = (h, far)
                t = threshold_for_far(s_full, labels, fold['calib'], h, far)
                false_alarms[k] += score_period(s_full, labels, fold['test'], h, t)['false_alarms']
                alarm = valid & (s_full[lo:hi] >= t)
                compact = alarm[valid]
                cum_wrap = np.concatenate([[0], np.cumsum(np.concatenate([compact, compact]))])
                cum = np.concatenate([[0], np.cumsum(alarm)])
                for w in windows:
                    observed[k] += int(alarm[w].any())
                    shifted[k] += window_has_alarm(cum_wrap, (rank[w[0]] + shifts) % n, len(w))
                    length = w[-1] - w[0] + 1
                    start = np.arange(w[0] % DAY, len(alarm) - length, DAY)
                    start = start[(start != w[0]) & (rank[start + length] - rank[start] == length)]
                    same_hour[k] += rng.random(N) < window_has_alarm(cum, start, length).mean()

    out = pd.DataFrame([{'horizon': h, 'far_target': far, 'actual_far': false_alarms[h, far] / days,
                         'events': n_events, 'caught': observed[h, far],
                         'chance_mean': shifted[h, far].mean(), 'chance_95th': np.percentile(shifted[h, far], 95),
                         'p_shift': p_value(shifted[h, far], observed[h, far]),
                         'same_hour_mean': same_hour[h, far].mean(),
                         'p_same_hour': p_value(same_hour[h, far], observed[h, far])} for h, far in keys])
    # Family-wide p: how often the luckiest of all tested settings looks at least this good by chance
    null_p = np.column_stack([1 - (np.searchsorted(np.sort(shifted[k]), shifted[k], 'left')) / N for k in keys])
    best = null_p.min(axis=1)
    out['p_shift_all'] = [(1 + (best <= p).sum()) / (1 + N) for p in out.p_shift]
    return out.set_index(['horizon', 'far_target'])


def false_alarms_by_threshold(scores, labels, period, h):
    """Every distinct 30-min block maximum as a threshold, with its number of false alarms."""
    lo, hi = labels.index.searchsorted(period[0]), labels.index.searchsorted(period[1])
    lab, s = labels.iloc[lo:hi], scores[lo:hi]
    idx = np.flatnonzero(lab.valid.to_numpy() & ~np.isnan(s))
    top, top_hit = (np.full(len(s) // 60 + 1, -np.inf) for _ in range(2))
    np.maximum.at(top, idx // 60, s[idx])
    hit = idx[lab.minutes_to_onset.to_numpy()[idx] <= h]
    np.maximum.at(top_hit, hit // 60, s[hit])
    top, top_hit = np.sort(top[np.isfinite(top)]), np.sort(top_hit[np.isfinite(top_hit)])
    t = np.unique(top)
    above = lambda a: len(a) - np.searchsorted(a, t, 'left')
    return t, above(top) - above(top_hit)


def matched_comparison(labels, a, b, horizons=HORIZONS):
    """a, b: (score_dir, column pattern such as 'xgboost_{h}'). b gets, in each test block, the lowest threshold that
    raises no more false alarms than a did. Tied scores can leave b with fewer; both counts are returned."""
    rows = []
    for fold in folds():
        for h in horizons:
            sa = fold_scores(a[0], fold, a[1].format(h=h), labels)
            sb = fold_scores(b[0], fold, b[1].format(h=h), labels)
            t, fa = false_alarms_by_threshold(sb, labels, fold['test'], h)
            for far in FAR_TARGETS:
                ra = score_period(sa, labels, fold['test'], h, threshold_for_far(sa, labels, fold['calib'], h, far))
                ok = fa <= ra['false_alarms']
                rb = score_period(sb, labels, fold['test'], h, t[ok][0] if ok.any() else np.inf)
                rows.append({'horizon': h, 'far_target': far, 'caught_a': len(ra['lead']), 'caught_b': len(rb['lead']),
                             'both': len(ra['lead'].index.intersection(rb['lead'].index)),
                             'false_alarms_a': ra['false_alarms'], 'false_alarms_b': rb['false_alarms']})
    return pd.DataFrame(rows).groupby(['horizon', 'far_target']).sum()


def main():
    labels, events = load_labels(), load_events_table()
    out = shift_test(labels, events)
    out.to_csv('results/xgboost_significance.csv')
    print(out.round(4).to_string())
    dev = matched_comparison(labels, (SCORE_DIR, 'xgboost_{h}'), (SCORE_DIR, 'deviation'))
    dev.to_csv('results/xgboost_vs_deviation_matched.csv')
    print('\na = XGBoost, b = deviation detector at the same number of test false alarms')
    print(dev.to_string())


if __name__ == '__main__':
    main()
