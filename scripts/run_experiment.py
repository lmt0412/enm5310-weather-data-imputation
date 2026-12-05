"""Run from repository root with PYTHONPATH=src. Test evaluation is explicit.

Once results/final_protocol.json exists, results/ holds the published run and
is never overwritten. Reproduce into a separate directory with --results-dir.
"""

import argparse
import json
import os
import platform
import runpy

p = argparse.ArgumentParser()
p.add_argument('stage', choices=['data', 'validation', 'final'])
p.add_argument(
    '--results-dir',
    help='write metrics, checkpoints and predictions here instead of the published locations '
    '(e.g. runs/reproduction, which Git ignores)',
)
a = p.parse_args()
if a.results_dir:
    # Must be set before the package is imported: paths are resolved at import time.
    os.environ['WEATHER_IMPUTATION_RESULTS'] = os.path.abspath(a.results_dir)

from weather_imputation import paths  # noqa: E402
from weather_imputation.config import CONFIG_PATH, SEEDS, snapshot  # noqa: E402
from weather_imputation.data import download, prepare  # noqa: E402
from weather_imputation.experiment import baseline_run, load, masks  # noqa: E402
from weather_imputation.neural import KINDS, evaluate, train  # noqa: E402

if paths.ISOLATED or not paths.PUBLISHED_PROTOCOL.exists():
    paths.guard_published('write run configuration')
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / f'config_used_{a.stage}.json').write_text(json.dumps(snapshot(), indent=2))

if a.stage == 'data':
    download()
    prepare()
elif a.stage == 'validation':
    paths.guard_published('rerun validation')
    baseline_run('validation', True)
    for kind in KINDS:
        for seed in SEEDS:
            train(kind, seed)
    evaluate('validation')
else:
    marker = paths.PROTOCOL
    checkpoints = sorted(paths.CHECKPOINTS.glob('*.pt'))
    expected = len(KINDS) * len(SEEDS)
    if len(checkpoints) != expected or not (paths.RESULTS / 'validation_neural.csv').exists():
        raise SystemExit(
            f'Complete all {expected} training runs and validation evaluation first '
            f'(looked in {paths.relative(paths.CHECKPOINTS)}).'
        )
    current = {f.name: paths.sha256(f) for f in checkpoints}
    for record_path in {paths.PUBLISHED_PROTOCOL, marker}:
        if record_path.exists():
            recorded = json.loads(record_path.read_text())['sha256']
            frozen = {os.path.basename(k): v for k, v in recorded.items() if k.endswith('.pt')}
            if frozen == current:
                raise SystemExit(
                    f'These checkpoints were already evaluated on test ({paths.relative(record_path)}); '
                    'inspect artifacts rather than silently rerunning.'
                )
    if marker.exists():
        raise SystemExit(
            f'{paths.relative(marker)} already records a final evaluation; '
            'use a new --results-dir for another run.'
        )
    # A fresh clone carries the published record; its own run must not overwrite it.
    paths.guard_published('start a new final evaluation')
    test_x, _ = load('test')
    masks('test', len(test_x))
    files = (
        checkpoints
        + sorted((paths.ROOT / 'src/weather_imputation').glob('*.py'))
        + [
            CONFIG_PATH,
            paths.PROCESSED / 'test.npz',
            paths.PROCESSED / 'scaler.npz',
            paths.PROCESSED / 'test_masks.npz',
            paths.MANIFEST,
        ]
    )
    record = {
        'note': 'Settings frozen before any test scores; no tuning on test.',
        'platform': platform.platform(),
        'python': platform.python_version(),
        'sha256': {paths.relative(f): paths.sha256(f) for f in files},
    }
    marker.write_text(json.dumps(record, indent=2))
    paths.FINAL_IN_PROGRESS = True
    baseline_run('test', True)
    evaluate('test')
    # Keep the final-stage authorization in this process for report generation.
    runpy.run_path(str(paths.ROOT / 'scripts/summarize.py'), run_name='__main__')
