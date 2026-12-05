"""Shared frozen evaluation masks and classical baselines."""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, ExpSineSquared, RBF, WhiteKernel

from .data import ROOT
from .masking import hidden_mask

CONDITIONS = [('random10', .1, None), ('random30', .3, None), ('random50', .5, None),
              ('block6', .3, 6), ('block12', .3, 12), ('block24', .3, 24)]


def load(split):
    with np.load(ROOT / f'data/processed/{split}.npz') as data:
        return data['x'], data['dates']


def masks(split, n):
    path = ROOT / f'data/processed/{split}_masks.npz'
    if path.exists():
        with np.load(path) as data:
            result = {name: data[name] for name, _, _ in CONDITIONS}
        if any(v.shape != (n, 168) for v in result.values()):
            raise ValueError('Stale masks: remove mask file after changing data')
        return result
    result = {name: np.array([hidden_mask(168, fraction, 5310 + i, block) for i in range(n)])
              for name, fraction, block in CONDITIONS}
    np.savez_compressed(path, **result)
    return result


def score(truth, pred, hidden):
    error = (pred - truth)[hidden]
    if not np.isfinite(error).all():
        raise ValueError('Nonfinite prediction')
    return {'mae_celsius': float(np.abs(error).mean()),
            'rmse_celsius': float(np.sqrt(np.square(error).mean())),
            'n_hidden': int(hidden.sum()), 'missing_fraction': float(hidden.mean())}


def interpolation(y, h):
    t = np.arange(len(y))
    return np.interp(t, t[~h], y[~h])


def climatology():
    hourly = pd.read_csv(ROOT / 'data/processed/hourly.csv', index_col=0, parse_dates=True).loc['2009':'2014']
    y = hourly.iloc[:, 0].dropna()
    table = y.groupby([y.index.month, y.index.hour]).mean()
    return table, y.mean()


def gp_predict(y, h):
    # Time is measured in days. Optimize on visible observations of each window.
    t = np.arange(len(y))[:, None] / 24
    kernel = (ConstantKernel(1., (1e-2, 1e2)) * RBF(1., (.05, 20.))
              + ConstantKernel(1., (1e-2, 1e2)) * ExpSineSquared(1., 1., (.1, 10.), 'fixed')
              + WhiteKernel(.01, (1e-5, 1.)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                                  random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=Warning)
        gp.fit(t[~h], y[~h])
    return gp.predict(t)


def baseline_run(split='validation', include_gp=False):
    x, dates = load(split)
    bank = masks(split, len(x))
    table, fallback = climatology()
    rows = []
    for name, _, _ in CONDITIONS:
        h = bank[name]
        methods = ['climatology', 'linear'] + (['gp'] if include_gp else [])
        for method in methods:
            start = time.perf_counter()
            pred = []
            for y, d, m in zip(x[:, :, 0], dates, h):
                if method == 'linear':
                    p = interpolation(y, m)
                elif method == 'gp':
                    p = gp_predict(y, m)
                else:
                    ts = pd.DatetimeIndex(d)
                    p = np.array([table.get((month, hour), fallback) for month, hour in zip(ts.month, ts.hour)])
                pred.append(p)
            rows.append({'split': split, 'condition': name, 'method': method, 'seed': -1,
                         'seconds': time.perf_counter() - start, **score(x[:,:,0], np.array(pred), h)})
            print(rows[-1], flush=True)
    path = ROOT / f'results/{split}_baselines.csv'
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--gp', action='store_true')
    args = parser.parse_args()
    baseline_run(args.split, args.gp)
