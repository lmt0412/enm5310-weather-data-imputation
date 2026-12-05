import unittest
import numpy as np
import pandas as pd
from weather_imputation.data import COLS, hourly_frame, windows
from weather_imputation.experiment import interpolation, score

class DataTests(unittest.TestCase):
    def frame(self):
        dates = pd.date_range('2009-01-01 00:10', periods=12, freq='10min')
        frame = pd.DataFrame(np.tile([10., 1000., 70., 2.], (12,1)), columns=COLS)
        frame['Date Time'] = dates
        return frame

    def test_end_timestamp_and_missing_hour(self):
        f = self.frame()
        hourly, _ = hourly_frame(f)
        self.assertEqual(hourly.loc['2009-01-01 00:00'].iloc[0], 10)
        hourly, _ = hourly_frame(f.drop(2))
        self.assertTrue(hourly.loc['2009-01-01 00:00'].isna().all())
        self.assertTrue(hourly.loc['2009-01-01 01:00'].notna().all())

    def test_duplicate_and_invalid_rejection(self):
        f = self.frame()
        hourly, audit = hourly_frame(pd.concat([f, f.iloc[[0]]]))
        self.assertEqual(audit['duplicate_rows_rejected'], 2)
        self.assertTrue(hourly.iloc[0].isna().all())
        f.loc[0, 'wv (m/s)'] = -9999
        hourly, audit = hourly_frame(f)
        self.assertEqual(audit['invalid_rows'], 1)
        self.assertTrue(hourly.iloc[0].isna().all())

    def test_window_gaps_not_compressed(self):
        frame = pd.DataFrame(np.ones((336,4)), index=pd.date_range('2015-01-01', periods=336, freq='h'))
        frame.iloc[10] = np.nan
        x, d = windows(frame, 168)
        self.assertEqual(len(x), 1)
        self.assertEqual(pd.Timestamp(d[0,0]), pd.Timestamp('2015-01-08'))

    def test_interpolation_never_reads_hidden_truth(self):
        h = np.array([True,False,True,False,True])
        a = interpolation(np.array([999.,1.,999.,3.,999.]), h)
        np.testing.assert_array_equal(a, [1,1,2,3,3])
        self.assertEqual(score(np.zeros((1,2)), np.array([[999.,2.]]), np.array([[False,True]]))['mae_celsius'], 2)
