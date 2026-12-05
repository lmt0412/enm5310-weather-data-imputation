"""Where inputs are read and outputs are written.

By default outputs go to the published locations (results/, checkpoints/,
data/processed/). Setting WEATHER_IMPUTATION_RESULTS to another directory
(scripts/run_experiment.py --results-dir) isolates a reproduction: its metrics,
checkpoints and predictions are written there and the published run is untouched.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data/processed'
PUBLISHED_RESULTS = ROOT / 'results'
# Source checksums of the published run; always read from the published location.
MANIFEST = PUBLISHED_RESULTS / 'data_manifest.json'
PUBLISHED_PROTOCOL = PUBLISHED_RESULTS / 'final_protocol.json'

RESULTS = Path(os.environ.get('WEATHER_IMPUTATION_RESULTS', PUBLISHED_RESULTS)).resolve()
ISOLATED = RESULTS != PUBLISHED_RESULTS.resolve()
CHECKPOINTS = RESULTS / 'checkpoints' if ISOLATED else ROOT / 'checkpoints'
PREDICTIONS = RESULTS / 'predictions' if ISOLATED else PROCESSED
PROTOCOL = RESULTS / 'final_protocol.json'

# Set by scripts/run_experiment.py while its final stage writes test results
# after recording the protocol for this run.
FINAL_IN_PROGRESS = False


def relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard_published(action):
    """Refuse to overwrite the published run once its test protocol has been recorded."""
    if ISOLATED and PROTOCOL.exists() and not FINAL_IN_PROGRESS:
        raise SystemExit(
            f'Refusing to {action}: this reproduction already has a frozen final protocol. '
            'Use a new --results-dir for another run.')
    if not ISOLATED and PUBLISHED_PROTOCOL.exists() and not FINAL_IN_PROGRESS:
        raise SystemExit(
            f'Refusing to {action}: results/ holds the published, frozen run. '
            'Write a reproduction elsewhere, e.g. scripts/run_experiment.py STAGE '
            '--results-dir runs/reproduction (or set WEATHER_IMPUTATION_RESULTS).')


def guard_processed_data():
    """Refuse to rewrite processed files whose hashes are part of the published record."""
    if not PUBLISHED_PROTOCOL.exists():
        return
    recorded = json.loads(PUBLISHED_PROTOCOL.read_text())['sha256']
    for name, digest in recorded.items():
        path = ROOT / name
        if name.startswith('data/processed/') and path.exists() and sha256(path) == digest:
            raise SystemExit(
                f'Refusing to rewrite {name}: it matches the published test protocol. '
                'Rewriting changes its SHA256 even with identical data. Use a fresh clone '
                'for a full reproduction, or rebuild only the coverage table into a separate '
                'directory: WEATHER_IMPUTATION_RESULTS=runs/reproduction '
                'python -m weather_imputation.data coverage')
