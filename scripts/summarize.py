"""Generate tables and figures from real measured results only."""

import json
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from weather_imputation.paths import PREDICTIONS, RESULTS, guard_published
from weather_imputation.config import CONDITIONS, SEEDS, TEST_YEAR
from weather_imputation.experiment import load, masks, interpolation
from weather_imputation.report import main_findings

guard_published('overwrite summary tables and figures')
RESULTS.mkdir(parents=True, exist_ok=True)

frames = []
for split in ['validation', 'test']:
    for group in ['baselines', 'neural']:
        p = RESULTS / f'{split}_{group}.csv'
        if p.exists():
            frames.append(pd.read_csv(p))
all_rows = pd.concat(frames, ignore_index=True)
all_rows.to_csv(RESULTS / 'all_metrics.csv', index=False)
summary = (
    all_rows.groupby(['split', 'condition', 'method'])
    .agg(
        mae_mean=('mae_celsius', 'mean'),
        mae_sd=('mae_celsius', 'std'),
        rmse_mean=('rmse_celsius', 'mean'),
        rmse_sd=('rmse_celsius', 'std'),
        inference_seconds_mean=('seconds', 'mean'),
        n_hidden=('n_hidden', 'first'),
    )
    .reset_index()
)
summary.to_csv(RESULTS / 'summary.csv', index=False)
test = summary[summary.split == 'test']
names = [v[0] for v in CONDITIONS]
fig, ax = plt.subplots(figsize=(10, 5))
for method, group in test.groupby('method'):
    g = group.set_index('condition').reindex(names)
    ax.errorbar(names, g.mae_mean, yerr=g.mae_sd.fillna(0), marker='o', capsize=3, label=method)
ax.set(
    ylabel='Hidden-temperature MAE (°C)',
    xlabel='Missingness condition',
    title=f'{TEST_YEAR} held-out test year; mean ± SD over training seeds',
)
ax.legend(ncol=2)
fig.tight_layout()
fig.savefig(RESULTS / 'test_mae.png', dpi=180)
plt.close(fig)
x, dates = load('test')
bank = masks('test', len(x))
with np.load(PREDICTIONS / 'test_predictions.npz') as predictions:
    examples = [name for name, _, block in CONDITIONS if block is not None][:3] or names[:3]
    example_seed = SEEDS[0]
    fig, axes = plt.subplots(len(examples), 1, figsize=(11, 3 * len(examples)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    # Fixed first complete test window and first configured seed; no curve-based selection.
    for ax, name in zip(axes, examples):
        h = bank[name][0]
        t = pd.DatetimeIndex(dates[0])
        truth = x[0, :, 0]
        ax.plot(t, truth, color='black', lw=1, label='truth')
        ax.scatter(t[~h], truth[~h], s=5, color='gray', label='visible')
        for method in ['multivariate', 'temperature_only', 'saits']:
            pred = predictions[f'{method}_{example_seed}_{name}'][0]
            ax.plot(t, np.where(h, pred, np.nan), label=method)
        ax.plot(t, np.where(h, interpolation(truth, h), np.nan), label='linear', ls='--')
        ax.set(ylabel='Temperature (°C)', title=name)
    axes[0].legend(ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(RESULTS / 'reconstructions.png', dpi=180)
    plt.close(fig)
lines = [
    '# Experimental results',
    '',
    'Real Jena observations, with artificial temperature gaps. This is offline reconstruction.',
    f'The {TEST_YEAR} test year was evaluated after freezing configurations and checkpoints.',
    f'Neural values are mean ± sample standard deviation over {len(SEEDS)} training seeds, using the same fixed masks.',
    'Classical baselines are deterministic and have no training-seed SD.',
    '',
    '| Condition | Method | MAE (°C) | RMSE (°C) |',
    '|---|---|---:|---:|',
]
for _, r in test.iterrows():

    def fmt(mean, sd):
        return f'{mean:.3f}' if pd.isna(sd) else f'{mean:.3f} ± {sd:.3f}'

    lines.append(
        f'| {r.condition} | {r.method} | {fmt(r.mae_mean, r.mae_sd)} | {fmt(r.rmse_mean, r.rmse_sd)} |'
    )
lines += [
    '',
    '![Test MAE](test_mae.png)',
    '',
    '![Reconstruction examples](reconstructions.png)',
    '',
    '## Interpretation and limits',
    '',
    'Compare methods separately under each missingness regime; good random-gap performance does not establish robustness to outages. '
    'The temperature-only ablation tests auxiliary-variable value with identical calendar information. '
    'Seed variability is training variability, not a confidence interval for station-to-station generalization. '
    'One fixed evaluation mask per window/condition is used; uncertainty over missingness patterns is not estimated.',
    '',
    'Complete-window selection favors periods with available auxiliary sensors. See coverage.csv for year/season retention. '
    'Sensor failures may also remove auxiliary channels; those cases are outside this experiment. '
    'Hyperparameters were kept modest with one configuration, early stopping on validation, and no large sweep. '
    'A negative result for a neural model remains an empirical result under this training budget.',
    '',
    'SAITS retains its MAE reconstruction/imputation objective; Transformer uses masked MSE. '
    'Their training objectives and parameter counts differ. GP optimizes a periodic-plus-RBF-plus-noise kernel per window '
    'with no optimizer restarts; local optima and convergence bounds remain possible. '
    'Timing columns distinguish inference from training logs; GP inference includes per-window fitting.',
    '',
    '## Reproducibility artifacts',
    '',
    'Source URLs/checksums: data_manifest.json. Cleaning audit: data_audit.json. '
    'Protocol/checkpoint hashes: final_protocol.json. '
    'Per-run training history and runtime: training_*.json. All metrics: all_metrics.csv. '
    'Frozen masks and checkpoints are local, excluded from Git; regenerate using documented commands and seeds.',
]
training = []
for path in sorted(RESULTS.glob('training_*.json')):
    run = json.loads(path.read_text())
    best = min(run['history'], key=lambda r: r['validation_mean_rmse'])
    training.append(
        {
            'method': run['kind'],
            'seed': run['seed'],
            'device': run['device'],
            'parameters': run['parameters'],
            'epochs': len(run['history']),
            'best_epoch': best['epoch'],
            'training_seconds': run['seconds'],
        }
    )
pd.DataFrame(training).to_csv(RESULTS / 'training_summary.csv', index=False)
winners = test.loc[test.groupby('condition').mae_mean.idxmin(), ['condition', 'method']]
lines += [
    '',
    '## Main findings',
    '',
    'Lowest mean MAE by condition: '
    + '; '.join(f'{r.condition}: {r.method}' for _, r in winners.iterrows())
    + '.',
    '',
    main_findings(test, names),
]
lines += [
    '',
    '## Training budget',
    '',
    '| Method | Seed | Backend | Parameters | Epochs | Best epoch | Seconds |',
    '|---|---:|---|---:|---:|---:|---:|',
]
for r in training:
    lines.append(
        f"| {r['method']} | {r['seed']} | {r['device']} | {r['parameters']} | {r['epochs']} | {r['best_epoch']} | {r['training_seconds']:.1f} |"
    )
lines += [
    '',
    'Training runtimes across CPU and Metal are not directly comparable. All reported inference timings use CPU.',
]
(RESULTS / 'README.md').write_text('\n'.join(lines) + '\n')
print(test.to_string(index=False))
