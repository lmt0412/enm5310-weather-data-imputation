"""Run from repository root with PYTHONPATH=src. Test evaluation is explicit."""

import argparse
import hashlib
import json
import platform
import sys
import subprocess
from pathlib import Path
from weather_imputation.data import ROOT, download, prepare
from weather_imputation.experiment import baseline_run, load, masks
from weather_imputation.neural import train, evaluate

p = argparse.ArgumentParser()
p.add_argument('stage', choices=['data', 'validation', 'final'])
a = p.parse_args()
if a.stage == 'data':
    download()
    prepare()
elif a.stage == 'validation':
    baseline_run('validation', True)
    for kind in ['multivariate', 'temperature_only', 'saits']:
        for seed in [0, 1, 2]:
            train(kind, seed)
    evaluate('validation')
else:
    marker = ROOT / 'results/final_protocol.json'
    checkpoints = sorted((ROOT / 'checkpoints').glob('*.pt'))
    if len(checkpoints) != 9 or not (ROOT / 'results/validation_neural.csv').exists():
        raise SystemExit('Complete all nine training runs and validation evaluation first.')
    sha = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in checkpoints
    }
    if marker.exists():
        frozen = {
            k: v
            for k, v in json.loads(marker.read_text())['sha256'].items()
            if k.startswith('checkpoints/')
        }
        # The committed marker records the published run. Refuse only if these exact
        # checkpoints were already evaluated; new checkpoints from a fresh reproduction may proceed.
        if frozen == sha:
            raise SystemExit(
                'These checkpoints were already evaluated on test; inspect artifacts rather than silently rerunning.'
            )
        print(
            f'{marker.name} describes different checkpoints (the published run); '
            'recording a new final protocol for this reproduction.',
            flush=True,
        )
    test_x, _ = load('test')
    masks('test', len(test_x))
    files = (
        checkpoints
        + list((ROOT / 'src/weather_imputation').glob('*.py'))
        + [
            ROOT / 'configs/experiment.json',
            ROOT / 'data/processed/test.npz',
            ROOT / 'data/processed/scaler.npz',
            ROOT / 'data/processed/test_masks.npz',
            ROOT / 'results/data_manifest.json',
        ]
    )
    record = {
        'note': 'Settings frozen before any test scores; no tuning on test.',
        'platform': platform.platform(),
        'python': platform.python_version(),
        'sha256': {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        },
    }
    marker.write_text(json.dumps(record, indent=2))
    baseline_run('test', True)
    evaluate('test')
    subprocess.run([sys.executable, 'scripts/summarize.py'], check=True)
