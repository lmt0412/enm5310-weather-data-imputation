"""Shared frozen evaluation masks and classical baselines."""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, ExpSineSquared, RBF, WhiteKernel

from .config import CONDITIONS, MASK_SEED, TRAIN_YEARS, VALIDATION_YEAR, TEST_YEAR, WINDOW
from .masking import hidden_mask
from .paths import PROCESSED, RESULTS, guard_published


def load(split):
    with np.load(PROCESSED / f'{split}.npz') as data:
        x, dates = data['x'], data['dates']
    if x.shape[1] != WINDOW:
        raise ValueError(f'{split}.npz has {x.shape[1]}-hour windows but the config expects {WINDOW}; '
                         'run prepare with this config')
    years = {'train': (TRAIN_YEARS[0], TRAIN_YEARS[-1]),
             'validation': (VALIDATION_YEAR, VALIDATION_YEAR),
             'test': (TEST_YEAR, TEST_YEAR)}
    first, last = years[split]
    if dates.shape != x.shape[:2] or dates.min() < np.datetime64(f'{first}-01-01') or dates.max() >= np.datetime64(f'{last + 1}-01-01'):
        raise ValueError(f'{split}.npz dates do not match configured split years; prepare data in a fresh checkout')
    return x, dates


def expected_masks(n):
    return {name: np.array([hidden_mask(WINDOW, fraction, MASK_SEED + i, block) for i in range(n)])
            for name, fraction, block in CONDITIONS}


def masks(split, n):
    """Frozen evaluation masks; a cached file is used only if it equals what the config generates."""
    path = PROCESSED / f'{split}_masks.npz'
    expected = expected_masks(n)
    if path.exists():
        with np.load(path) as data:
            cached = {name: data[name] for name in data.files}
        if cached.keys() != expected.keys() or any(
                not np.array_equal(cached[k], expected[k]) for k in expected):
            raise ValueError(f'Stale masks in {path.name}: they do not match the current config and '
                             'window count; remove the file deliberately if the change is intended')
        return cached
    np.savez_compressed(path, **expected)
    return expected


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
    hourly = pd.read_csv(PROCESSED / 'hourly.csv', index_col=0, parse_dates=True)
    hourly = hourly.loc[str(TRAIN_YEARS[0]):str(TRAIN_YEARS[-1])]
    y = hourly.iloc[:, 0].dropna()
    table = y.groupby([y.index.month, y.index.hour]).mean()
    return table, y.mean()


def gp_predict(y, h):
    """Return (prediction, warnings raised while fitting) for one window.

    Time is measured in days. Optimize on visible observations of each window.
    Warnings are recorded rather than printed so non-convergence can be counted.
    """
    t = np.arange(len(y))[:, None] / 24
    kernel = (ConstantKernel(1., (1e-2, 1e2)) * RBF(1., (.05, 20.))
              + ConstantKernel(1., (1e-2, 1e2)) * ExpSineSquared(1., 1., (.1, 10.), 'fixed')
              + WhiteKernel(.01, (1e-5, 1.)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0,
                                  random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gp.fit(t[~h], y[~h])
    return gp.predict(t), caught


def classify(caught):
    """Split GP fitting warnings into optimizer non-convergence, bound hits and others.

    scikit-learn reports both a failed L-BFGS run and a hyperparameter ending
    near its bound as ConvergenceWarning; they mean different things.
    """
    convergence = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    bound = [w for w in convergence if 'close to the specified' in str(w.message)]
    return {'optimizer_warnings': len(convergence) - len(bound), 'bound_warnings': len(bound),
            'other_warnings': len(caught) - len(convergence),
            'messages': ' | '.join(sorted({str(w.message) for w in caught}))}


def baseline_run(split='validation', include_gp=False):
    x, dates = load(split)
    bank = masks(split, len(x))
    table, fallback = climatology()
    guard_published(f'overwrite {split} baseline results')
    rows, diagnostics = [], []
    for name, _, _ in CONDITIONS:
        h = bank[name]
        methods = ['climatology', 'linear'] + (['gp'] if include_gp else [])
        for method in methods:
            start = time.perf_counter()
            pred = []
            for i, (y, d, m) in enumerate(zip(x[:, :, 0], dates, h)):
                if method == 'linear':
                    p = interpolation(y, m)
                elif method == 'gp':
                    p, caught = gp_predict(y, m)
                    diagnostics.append({'split': split, 'condition': name, 'window': i,
                                        'window_start': str(pd.Timestamp(d[0])), **classify(caught)})
                else:
                    ts = pd.DatetimeIndex(d)
                    p = np.array([table.get((month, hour), fallback) for month, hour in zip(ts.month, ts.hour)])
                pred.append(p)
            row = {'split': split, 'condition': name, 'method': method, 'seed': -1,
                   'seconds': time.perf_counter() - start, **score(x[:,:,0], np.array(pred), h)}
            if method == 'gp':
                fits = [r for r in diagnostics if r['condition'] == name]
                row['gp_windows_optimizer_not_converged'] = sum(r['optimizer_warnings'] > 0 for r in fits)
                row['gp_windows_hyperparameter_at_bound'] = sum(r['bound_warnings'] > 0 for r in fits)
            rows.append(row)
            print(rows[-1], flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / f'{split}_baselines.csv', index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(RESULTS / f'{split}_gp_diagnostics.csv', index=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--gp', action='store_true')
    args = parser.parse_args()
    baseline_run(args.split, args.gp)
