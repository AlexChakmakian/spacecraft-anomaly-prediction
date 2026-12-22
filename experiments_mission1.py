"""Score the planned experiments in EXPERIMENTS.md with the same luck test as the main results.

For each model: catches, chance level and false alarms with the calibration-year threshold and with monthly resets.
Writes results/experiments.csv (all settings) and results/experiments_by_block.csv (main setting, per test block).
"""

import os

import pandas as pd

from history_mission1 import CROSS_DIR, LONG_DIR
from label_mission1 import load_labels
from recalibration_mission1 import MAIN, MAIN_DAYS, collect, summarize
from significance_mission1 import SCORE_DIR, load_events_table
from temporal_mission1 import NO_COUNTER_DIR, SCORE_DIR as CNN_DIR

# name: (score folder, column prefix)
RUNS = {'cnn original': (CNN_DIR, 'cnn'), '1 cnn no counters': (NO_COUNTER_DIR, 'cnn'),
        'xgboost original': (SCORE_DIR, 'xgboost'), '2a xgboost long history': (LONG_DIR, 'xgboost'),
        '2b xgboost cross-channel': (CROSS_DIR, 'xgboost')}


def main():
    labels, events = load_labels(), load_events_table()
    tables, blocks = {}, {}
    for name, (score_dir, prefix) in RUNS.items():
        if not os.path.exists(score_dir):
            continue
        for days in (None, MAIN_DAYS):
            key = name, f'last {days} days' if days else 'fixed'
            rows, null, monthly = collect(labels, events, prefix, score_dir, days)
            far = monthly.groupby(['horizon', 'far_target'])[['false_alarms', 'days']].sum()
            table, _ = summarize(rows, null, ['horizon', 'far_target'])
            tables[key] = table.assign(actual_far=far.false_alarms / far.days)
            at_main = lambda d: d[(d.horizon == MAIN[0]) & (d.far_target == MAIN[1])].groupby('fold')
            m, r = at_main(monthly)[['false_alarms', 'days']].sum(), at_main(rows)
            blocks[key] = pd.DataFrame({'far_per_day': m.false_alarms / m.days, 'events': r.size(),
                                        'caught': r.caught.sum(), 'chance': r.chance.sum()})
    names = ['model', 'threshold']
    tables, blocks = pd.concat(tables, names=names), pd.concat(blocks, names=names)
    tables.to_csv('results/experiments.csv')
    blocks.to_csv('results/experiments_by_block.csv')
    pd.set_option('display.width', 200)
    print(tables.round(3).to_string(), '\n\nMain setting by test block\n', blocks.round(2).to_string())


if __name__ == '__main__':
    main()
