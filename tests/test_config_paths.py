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



class ConfigOverrideTests(unittest.TestCase):
    def test_override_controls_model_and_window_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=json.loads((ROOT/'configs/experiment.json').read_text())
            config['data']['window_hours']=72
            config['model'].update(d_model=32,num_layers=1,dim_feedforward=64)
            config['saits'].update(d_model=32,n_layers=1,d_k=8,d_v=8,d_ffn=64)
            config['training']['max_epochs']=2
            config['evaluation']['training_seeds']=[7]
            config_path=Path(tmp)/'config.json';config_path.write_text(json.dumps(config))
            code=('from weather_imputation.config import WINDOW,TRAINING,SEEDS; '
                  'from weather_imputation.neural import Imputer; '
                  'assert WINDOW==72 and TRAINING["max_epochs"]==2 and SEEDS==[7]; '
                  'm=Imputer("multivariate"); '
                  'assert m.position.shape==(1,72,32) and len(m.net.layers)==1; '
                  's=Imputer("saits"); '
                  'assert sum(p.numel() for p in s.parameters())<137568')
            # The Transformer assertions establish actual construction from config;
            # SAITS construction validates its overridden head/feature dimensions.
            env=dict(os.environ,WEATHER_IMPUTATION_CONFIG=str(config_path),
                     WEATHER_IMPUTATION_RESULTS=tmp,PYTHONPATH=str(ROOT/'src'))
            subprocess.run([sys.executable,'-c',code],env=env,check=True,capture_output=True,text=True)

class SplitCacheTests(unittest.TestCase):
    def test_cached_dates_cannot_cross_configured_split(self):
        from weather_imputation import experiment
        with tempfile.TemporaryDirectory() as tmp:
            dates=np.array([np.arange(np.datetime64('2015-01-01T00'),np.datetime64('2015-01-08T00'),np.timedelta64(1,'h'))])
            np.savez(Path(tmp)/'validation.npz',x=np.ones((1,168,4)),dates=dates)
            with mock.patch.object(experiment,'PROCESSED',Path(tmp)),mock.patch.object(experiment,'VALIDATION_YEAR',2014):
                with self.assertRaisesRegex(ValueError,'split years'):
                    experiment.load('validation')

if __name__ == '__main__':
    unittest.main()
