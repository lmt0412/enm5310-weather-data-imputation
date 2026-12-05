"""Experiment settings read from configs/experiment.json (or WEATHER_IMPUTATION_CONFIG).

The JSON file is the single source of truth: data windows, masking regimes,
model sizes and training settings are taken from it, and each run records the
configuration it used.
"""
import json
import os
from pathlib import Path

from .paths import ROOT

CONFIG_PATH = Path(os.environ.get('WEATHER_IMPUTATION_CONFIG', ROOT / 'configs/experiment.json'))
CONFIG = json.loads(CONFIG_PATH.read_text())

DATA = CONFIG['data']
MASKING = CONFIG['masking']
MODEL = CONFIG['model']
SAITS = CONFIG['saits']
TRAINING = CONFIG['training']
SEEDS = CONFIG['evaluation']['training_seeds']

WINDOW = DATA['window_hours']
TRAIN_YEARS = range(DATA['train_years'][0], DATA['train_years'][1] + 1)
VALIDATION_YEAR = DATA['validation_year']
TEST_YEAR = DATA['test_year']
FIRST_YEAR, LAST_YEAR = TRAIN_YEARS[0], TEST_YEAR
MASK_SEED = MASKING['evaluation_mask_seed']


def conditions():
    """(name, fraction, block_hours) for every evaluation regime, random before block."""
    random_part = [(f'random{round(f * 100)}', f, None) for f in MASKING['random_fractions']]
    block_part = [(f'block{b}', MASKING['block_target_fraction'], b) for b in MASKING['block_hours']]
    return random_part + block_part


CONDITIONS = conditions()


def snapshot():
    return {'path': str(CONFIG_PATH), 'config': CONFIG}
