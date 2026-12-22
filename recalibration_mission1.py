"""Three checks on the saved XGBoost and CNN scores. No retraining.

1. Recalibration: reset the alarm threshold every month from the previous 90 days only (30 and 365 days are
   sensitivity checks), instead of keeping one threshold for two years.
2. Per class: do the catches of class_7, class_3 and the rest beat the same alarms moved to random times?
3. Power: how strong would early warning have to be for 57 anomalies to reveal it?

The rule (monthly, 90 days) and the main setting (30 min, 1 false alarm per day) were fixed before running this.
The past window stops 90 minutes before each reset, so every label it uses is already settled.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_mission1 import FAR_TARGETS, score_period, threshold_for_far
from label_mission1 import HORIZONS, MAIN_CLASSES, WINDOW, folds, load_labels
from significance_mission1 import (DAY, N, SCORE_DIR, false_alarms_by_threshold, fold_scores, load_events_table, p_value,
                                   window_has_alarm)
from temporal_mission1 import SCORE_DIR as CNN_DIR

MODELS = {'xgboost': SCORE_DIR, 'cnn': CNN_DIR}
MAIN_DAYS, OTHER_DAYS = 90, [30, 365]
GAP = WINDOW + pd.Timedelta(minutes=max(HORIZONS))
MAIN = (30, 1)


def recalibrated(scores, labels, fold, h, days):
    """{target: threshold at every test step}, each month's threshold set on the `days` before that month."""
    lo, hi = labels.index.searchsorted(fold['test'][0]), labels.index.searchsorted(fold['test'][1])
    out = {far: np.empty(hi - lo) for far in FAR_TARGETS}
    for start in pd.date_range(*fold['test'], freq='MS', inclusive='left'):
        a = labels.index.searchsorted(start) - lo
        b = labels.index.searchsorted(start + pd.DateOffset(months=1)) - lo
        past = (start - pd.Timedelta(days=days), start - GAP)
        t, fa = false_alarms_by_threshold(scores, labels, past, h)
        valid_days = labels.valid.iloc[slice(*labels.index.searchsorted(past))].sum() / DAY
        for far in FAR_TARGETS:
            over = np.flatnonzero(fa > far * valid_days)  # lowest threshold above every violation
            i = over[-1] + 1 if len(over) else 0
            out[far][a:b] = t[i] if i < len(t) else np.inf
    return out


def collect(labels, events, model, score_dir, days):
    """Catches, chance level and false alarms for every setting. days=None keeps the calibration-year threshold."""
    rng = np.random.default_rng(0)
    rows, null, monthly = [], [], []
    for fold in folds():
        lo, hi = labels.index.searchsorted(fold['test'][0]), labels.index.searchsorted(fold['test'][1])
        lab = labels.iloc[lo:hi]
        valid = lab.valid.to_numpy()
        n = int(valid.sum())
        rank = np.concatenate([[0], np.cumsum(valid)])
        minutes, ids = lab.minutes_to_onset.to_numpy(), lab.next_id.astype(object).to_numpy()
        shifts = rng.integers(0, n, N)
        for h in HORIZONS:
            s = fold_scores(score_dir, fold, f'{model}_{h}', labels)
            thresholds = recalibrated(s, labels, fold, h, days) if days else {
                far: np.full(hi - lo, threshold_for_far(s, labels, fold['calib'], h, far)) for far in FAR_TARGETS}
            near = np.flatnonzero(valid & (minutes <= h))
            for far, t in thresholds.items():
                alarm = valid & (s[lo:hi] >= t)
                full = np.full(len(labels), np.nan, np.float32)
                full[lo:hi] = alarm
                r = score_period(full, labels, fold['test'], h, 1)
                compact = alarm[valid]
                cum = np.concatenate([[0], np.cumsum(np.concatenate([compact, compact]))])
                for e in pd.unique(ids[near]):
                    w = near[ids[near] == e]
                    hit = window_has_alarm(cum, (rank[w[0]] + shifts) % n, len(w))
                    rows.append({'horizon': h, 'far_target': far, 'ID': e, 'Class': events.Class[e], 'fold': fold['name'],
                                 'caught': alarm[w].any(), 'chance': hit.mean()})
                    null.append(hit)
                monthly.append({'horizon': h, 'far_target': far, 'fold': fold['name'], 'false_alarms': r['false_alarms'],
                                'days': r['days']})
                if (h, far) == MAIN:
                    blocks = pd.Series(alarm, lab.index).resample('30min').max().resample('MS').sum()
                    monthly[-1]['by_month'] = blocks / (pd.Series(valid, lab.index).resample('MS').sum() / DAY)
    return pd.DataFrame(rows), np.array(null), pd.DataFrame(monthly)


def summarize(rows, null, groups):
    """Catches vs chance per group of anomalies, with p-values adjusted over all rows of the returned table."""
    out, draws = [], []
    for key, idx in rows.groupby(groups).indices.items():
        d = null[idx].sum(axis=0)
        draws.append(d)
        r = rows.iloc[idx]
        out.append({**dict(zip(groups, key)), 'events': len(r), 'caught': int(r.caught.sum()), 'chance_mean': d.mean(),
                    'p': p_value(d, r.caught.sum())})
    null_p = np.column_stack([1 - np.searchsorted(np.sort(d), d, 'left') / N for d in draws])
    best = null_p.min(axis=1)
    out = pd.DataFrame(out)
    out['p_adjusted'] = [(1 + (best <= p).sum()) / (1 + N) for p in out.p]
    return out.set_index(groups), np.quantile(best, 0.05)


def power(chance, alpha, rng, n=20000):
    """Smallest share of anomalies that must give real warning for an 80% chance of p <= alpha."""
    draws = (rng.random((n, len(chance))) < chance).sum(axis=1)
    need = next(c for c in range(len(chance) + 2) if (draws >= c).mean() <= alpha)
    for q in np.arange(0, 1.001, 0.01):
        if ((rng.random((n, len(chance))) < q + (1 - q) * chance).sum(axis=1) >= need).mean() >= 0.8:
            return need, q
    return need, np.nan


def main():
    labels, events = load_labels(), load_events_table()
    tables, by_class, months, powers = {}, {}, {}, []
    rng = np.random.default_rng(1)
    for model, score_dir in MODELS.items():
        for days in [None, MAIN_DAYS, *OTHER_DAYS]:
            name = f'last {days} days' if days else 'fixed'
            rows, null, monthly = collect(labels, events, model, score_dir, days)
            g = monthly.groupby(['horizon', 'far_target'])[['false_alarms', 'days']].sum()
            table, alpha_adj = summarize(rows, null, ['horizon', 'far_target'])
            tables[model, name] = table.assign(actual_far=g.false_alarms / g.days)
            m = monthly[(monthly.horizon == MAIN[0]) & (monthly.far_target == MAIN[1])]
            months[model, name] = pd.concat(m.by_month.tolist())
            print(model, name, 'false alarms/day by test block',
                  (m.false_alarms / m.days).round(2).tolist(), flush=True)
            if days in (None, MAIN_DAYS):
                keep = (rows.far_target == MAIN[1]).to_numpy()
                r = rows[keep].reset_index(drop=True)
                r['group'] = r.Class.where(r.Class.isin(MAIN_CLASSES), 'other')
                by_class[model, name], _ = summarize(r, null[keep], ['horizon', 'group'])
                main_rows = r[r.horizon == MAIN[0]]
                for group, c in [('all', main_rows), *main_rows.groupby('group')]:
                    for test, alpha in [('single planned test', 0.05), ('adjusted for 12 settings', alpha_adj)]:
                        need, q = power(c.chance.to_numpy(), alpha, rng)
                        powers.append({'model': model, 'threshold': name, 'group': group, 'test': test, 'events': len(c),
                                       'chance': c.chance.sum(), 'catches_needed': need, 'real_warning_share_needed': q})
    names = ['model', 'threshold']
    tables, by_class = pd.concat(tables, names=names), pd.concat(by_class, names=names)
    powers = pd.DataFrame(powers).set_index(['model', 'threshold', 'group', 'test'])
    tables.to_csv('results/recalibration.csv')
    by_class.to_csv('results/by_class_significance.csv')
    powers.to_csv('results/power.csv')

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True, layout='constrained')
    for ax, model in zip(axes, MODELS):
        for name, c in [('fixed', 'tab:red'), (f'last {MAIN_DAYS} days', 'tab:blue')]:
            ax.plot(months[model, name].clip(lower=0.03), color=c, lw=1.2, label=f'threshold: {name}')
        ax.axhline(1, color='gray', ls='--', lw=1)
        ax.set(title=f'{model}, 30 min horizon (dashed: target)', yscale='log')
    axes[0].set_ylabel('alarm blocks per day, by month')
    axes[0].legend()
    fig.savefig('plots/recalibration.png', dpi=110)

    pd.set_option('display.width', 200)
    print(tables.round(3).to_string(), '\n\nPer class, target 1 per day\n', by_class.round(3).to_string(),
          '\n\nPower at 30 min, 1 per day\n', powers.round(3).to_string())


if __name__ == '__main__':
    main()
