"""Config wiring, output isolation and mask-cache checks."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from weather_imputation import paths
from weather_imputation.config import CONDITIONS
from weather_imputation.experiment import masks

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_conditions_match_published_protocol(self):
        self.assertEqual(CONDITIONS, [('random10', .1, None), ('random30', .3, None),
                                      ('random50', .5, None), ('block6', .3, 6),
                                      ('block12', .3, 12), ('block24', .3, 24)])

    def test_model_sizes_match_published_runs(self):
        import torch  # noqa: F401  (neural tests already require torch)
        from weather_imputation.neural import Imputer
        for kind in ['multivariate', 'temperature_only', 'saits']:
            record = ROOT / f'results/training_{kind}_0.json'
            if not record.exists():
                self.skipTest('published training records not present')
            published = json.loads(record.read_text())['parameters']
            self.assertEqual(sum(p.numel() for p in Imputer(kind).parameters()), published, kind)


class MaskCacheTests(unittest.TestCase):
    def test_cached_masks_must_match_config(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('weather_imputation.experiment.PROCESSED', Path(tmp)):
            first = masks('validation', 3)
            np.testing.assert_array_equal(masks('validation', 3)['block6'], first['block6'])
            tampered = dict(first)
            tampered['block6'] = ~first['block6']
            np.savez_compressed(Path(tmp) / 'validation_masks.npz', **tampered)
            with self.assertRaises(ValueError):
                masks('validation', 3)


class IsolationTests(unittest.TestCase):
    def test_published_results_are_protected(self):
        if not paths.PUBLISHED_PROTOCOL.exists() or paths.ISOLATED:
            self.skipTest('needs the published protocol and default output location')
        with self.assertRaises(SystemExit):
            paths.guard_published('test')

    def test_results_dir_redirects_all_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = ('from weather_imputation import paths; paths.guard_published("test"); '
                    'print(paths.ISOLATED, paths.CHECKPOINTS, paths.PREDICTIONS, paths.MANIFEST)')
            env = dict(os.environ, WEATHER_IMPUTATION_RESULTS=tmp,
                       PYTHONPATH=str(ROOT / 'src'))
            out = subprocess.run([sys.executable, '-c', code], env=env, check=True,
                                 capture_output=True, text=True).stdout.split()
            resolved = str(Path(tmp).resolve())
            self.assertEqual(out[0], 'True')
            self.assertTrue(out[1].startswith(resolved) and out[2].startswith(resolved))
            self.assertEqual(out[3], str(paths.MANIFEST))


if __name__ == '__main__':
    unittest.main()
