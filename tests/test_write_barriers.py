"""Regression checks for command entry points that previously bypassed freezing."""
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from weather_imputation import paths, data, neural

class WriteBarrierTests(unittest.TestCase):
    def test_all_auxiliary_writers_refuse_published_output(self):
        with TemporaryDirectory() as tmp:
            marker=Path(tmp)/'final_protocol.json';marker.write_text('{}')
            with patch.object(paths,'ISOLATED',False),patch.object(paths,'PUBLISHED_PROTOCOL',marker),patch.object(paths,'FINAL_IN_PROGRESS',False):
                with patch.object(data.pd,'read_csv',side_effect=AssertionError('guard must run first')):
                    with self.assertRaises(SystemExit): data.coverage()
                with patch.object(neural,'tensors',side_effect=AssertionError('guard must run first')):
                    with self.assertRaises(SystemExit): neural.train('multivariate',0,epochs=1,smoke=True)
                with self.assertRaises(SystemExit):
                    runpy.run_path(str(paths.ROOT/'scripts/summarize.py'),run_name='__main__')

    def test_isolated_coverage_creates_output_directory(self):
        import pandas as pd
        import numpy as np
        with TemporaryDirectory() as tmp:
            base=Path(tmp);processed=base/'processed';processed.mkdir()
            output=base/'new-results'
            index=pd.date_range('2009-01-01',periods=168,freq='h')
            pd.DataFrame(np.ones((168,4)),index=index).to_csv(processed/'hourly.csv')
            for name in ['train','validation','test']:
                np.savez(processed/f'{name}.npz',dates=index.to_numpy()[None,:])
            with patch.object(data,'PROCESSED',processed),patch.object(data,'RESULTS',output),patch.object(data,'guard_published'),patch.object(data,'split_frames',return_value={'train':pd.DataFrame(np.ones((168,4)),index=index)}),patch('builtins.print'):
                data.coverage()
            self.assertTrue((output/'coverage.csv').exists())

class GPDiagnosticsTests(unittest.TestCase):
    def test_optimizer_and_bound_warnings_are_distinguished(self):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        from weather_imputation.experiment import classify
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.warn('lbfgs failed to converge', ConvergenceWarning)
            warnings.warn('value is close to the specified upper bound', ConvergenceWarning)
            warnings.warn('another diagnostic', UserWarning)
        result=classify(caught)
        self.assertEqual(result['optimizer_warnings'],1)
        self.assertEqual(result['bound_warnings'],1)
        self.assertEqual(result['other_warnings'],1)
        self.assertIn('lbfgs failed', result['messages'])

class ReproductionFreezeTests(unittest.TestCase):
    def test_completed_isolated_run_requires_a_new_directory(self):
        with TemporaryDirectory() as tmp:
            marker=Path(tmp)/'final_protocol.json';marker.write_text('{}')
            with patch.object(paths,'ISOLATED',True),patch.object(paths,'PROTOCOL',marker),patch.object(paths,'FINAL_IN_PROGRESS',False):
                with self.assertRaisesRegex(SystemExit,'new --results-dir'):
                    paths.guard_published('overwrite configuration')
                with patch.object(paths,'FINAL_IN_PROGRESS',True):
                    paths.guard_published('finish authorized final report')
