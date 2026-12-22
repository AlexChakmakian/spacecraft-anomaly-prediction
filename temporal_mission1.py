"""Temporal model for Mission 1: a small causal 1D-CNN on the raw 30s sequences, one network for all three horizons.

Same folds, training rows and 60-minute input limit as XGBoost. Design fixed before looking at any test result:
no tuning, a fixed number of epochs, and the average of three random seeds.
Main test, chosen in advance: 30-minute horizon at a target of 1 false alarm per day.
--hide-counters is experiment 1 in EXPERIMENTS.md: the network sees only the changes of counters, not their level.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from clean_mission1 import OUT_DIR, load_cleaned
from features_mission1 import load_training_table
from label_mission1 import HORIZONS, folds, load_labels

SCORE_DIR = f'{OUT_DIR}/scores_cnn'
NO_COUNTER_DIR = f'{OUT_DIR}/scores_cnn_no_counters'
SEEDS = [0, 1, 2]
EPOCHS, BATCH, LR = 8, 256, 1e-3
WIDTH, DROPOUT = 32, 0.2
DILATIONS = [1, 2, 4, 8, 16, 28]  # sees 119 steps; with the one-step change below, 120 of the 121 allowed
CONTEXT = 121  # steps in [t - 60 min, t]


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        self.norm, self.drop = nn.BatchNorm1d(WIDTH), nn.Dropout(DROPOUT)

    def forward(self, x):
        return x + self.drop(torch.relu(self.norm(self.conv(nn.functional.pad(x, (self.pad, 0))))))


class CausalCNN(nn.Module):
    """Input: batch x channel x time (raw telemetry). Output: batch x horizon x time (logits), one step shorter."""

    def __init__(self, mean, std, change_std):
        super().__init__()
        for name, v in [('mean', mean), ('std', std), ('change_std', change_std)]:
            self.register_buffer(name, torch.tensor(v, dtype=torch.float32)[None, :, None])
        self.net = nn.Sequential(nn.Conv1d(2 * len(mean), WIDTH, 1), *[Block(d) for d in DILATIONS],
                                 nn.Conv1d(WIDTH, len(HORIZONS), 1))

    def forward(self, x):
        level = (x[..., 1:] - self.mean) / self.std
        change = (x[..., 1:] - x[..., :-1]) / self.change_std
        return self.net(torch.cat([level, change], 1).nan_to_num(0).clamp(-10, 10))


def scaling(x):
    """Per-channel mean, spread and one-step-change spread from training telemetry. Constant channels get spread 1."""
    std, change = np.nanstd(x[::20], axis=0), np.nanstd(x[1::20] - x[:-1:20][:len(x[1::20])], axis=0)
    fix = lambda s: np.where(np.isfinite(s) & (s > 1e-8), s, 1)
    return np.nan_to_num(np.nanmean(x[::20], axis=0)), fix(std), fix(change)


def counters(x):
    """Channels that change but never decrease in x. Their later levels always lie outside the training range."""
    change = np.diff(x, axis=0)
    return ~(change < 0).any(axis=0) & (change > 0).any(axis=0)


def train(x, rows, y, stats, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CausalCNN(*stats)
    with torch.no_grad():  # start from the base rate
        model.net[-1].bias.copy_(torch.logit(torch.tensor(y.mean(axis=0), dtype=torch.float32)))
    steps = epochs * (len(rows) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps)
    offsets = np.arange(1 - CONTEXT, 1)
    history = []
    for _ in range(epochs):
        order, total = rng.permutation(len(rows)), 0.0
        for i in range(len(rows) // BATCH):
            b = order[i * BATCH:(i + 1) * BATCH]
            xb = torch.from_numpy(x[rows[b][:, None] + offsets].transpose(0, 2, 1))
            loss = nn.functional.binary_cross_entropy_with_logits(model(xb)[..., -1], torch.from_numpy(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        history.append(total / (len(rows) // BATCH))
    return model.eval(), history


@torch.no_grad()
def score(model, x, lo, hi, chunk=50000):
    """Probabilities for grid positions [lo, hi). Convolutions are causal, so one pass scores every step."""
    out = np.empty((hi - lo, len(HORIZONS)), np.float32)
    for a in range(lo, hi, chunk):
        b = min(a + chunk, hi)
        p = torch.sigmoid(model(torch.from_numpy(x[a - CONTEXT + 1:b].T[None].copy())))[0, :, -(b - a):]
        out[a - lo:b - lo] = p.numpy().T
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fold', help='only this fold, e.g. test_2006_2007')
    p.add_argument('--hide-counters', action='store_true')
    args = p.parse_args()
    score_dir = NO_COUNTER_DIR if args.hide_counters else SCORE_DIR
    os.makedirs(score_dir, exist_ok=True)
    labels = load_labels()
    grid = labels.index
    first_train_end = grid.searchsorted(next(iter(folds()))['train'][1])
    row_times = load_training_table(labels).index
    x = load_cleaned(grid[0], grid[-1])
    assert x.index.equals(grid)
    channels, x = x.columns, x.to_numpy(np.float32)
    hidden = counters(x[:first_train_end]) if args.hide_counters else np.zeros(len(channels), bool)
    print('level hidden:', list(channels[hidden]), flush=True)
    for fold in folds():
        if args.fold and fold['name'] != args.fold:
            continue
        times = row_times[(row_times >= fold['train'][0]) & (row_times <= fold['train'][1])]
        rows = grid.get_indexer(times)
        y = labels[[f'y_{h}' for h in HORIZONS]].iloc[rows].to_numpy(np.float32)
        stats = scaling(x[:grid.searchsorted(fold['train'][1])])
        stats[1][hidden] = np.inf  # level / inf = 0
        lo, hi = grid.searchsorted(fold['calib'][0]), grid.searchsorted(fold['test'][1])
        out = {}
        for seed in SEEDS:
            t0 = time.time()
            model, history = train(x, rows, y, stats, seed)
            t1 = time.time()
            for h, s in zip(HORIZONS, score(model, x, lo, hi).T):
                out[f'cnn_seed{seed}_{h}'] = s
            print(f'{fold["name"]} seed {seed}: {len(rows):,} rows, loss {history[0]:.4f} -> {history[-1]:.4f}, '
                  f'train {t1 - t0:.0f}s, score {time.time() - t1:.0f}s', flush=True)
        for h in HORIZONS:
            out[f'cnn_{h}'] = np.mean([out[f'cnn_seed{s}_{h}'] for s in SEEDS], axis=0)
        pd.DataFrame(out, index=grid[lo:hi]).to_parquet(f'{score_dir}/{fold["name"]}.parquet')


if __name__ == '__main__':
    main()
