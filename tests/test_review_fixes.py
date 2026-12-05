import io
import unittest
import zipfile

import numpy as np
import pandas as pd

from weather_imputation.data import check_zip, coverage_table
from weather_imputation.report import main_findings

CONDITIONS = ['random10', 'random30', 'random50', 'block6', 'block12', 'block24']


class ZipTests(unittest.TestCase):
    def test_corrupted_member_is_rejected(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive:
            archive.writestr('a.csv', 'x' * 100)
        good = buffer.getvalue()
        check_zip(good, 'good.zip')
        bad = bytearray(good)
        bad[bad.find(b'xxxx')] = ord('y')
        with self.assertRaises(zipfile.BadZipFile):
            check_zip(bytes(bad), 'bad.zip')


class CoverageTests(unittest.TestCase):
    def test_december_joins_following_winter(self):
        index = pd.date_range('2014-12-01', '2015-02-28 23:00', freq='h')
        frame = pd.DataFrame(np.ones((len(index), 4)), index=index)
        table = coverage_table({'all': frame}, {'all': index[:168].to_numpy()})
        djf = table[table.season == 'DJF']
        self.assertEqual(len(djf), 1)
        row = djf.iloc[0]
        self.assertEqual(row.season_year, 2015)
        self.assertEqual(row.hours, len(index))
        self.assertEqual(row.retained_window_hours, 168)


class FindingsTests(unittest.TestCase):
    def table(self, aux_wins=6, linear_random10=True):
        rows = []
        for i, condition in enumerate(CONDITIONS):
            rows += [{'condition': condition, 'method': 'multivariate', 'mae_mean': 1.0 if i < aux_wins else 2.0},
                     {'condition': condition, 'method': 'temperature_only', 'mae_mean': 1.5},
                     {'condition': condition, 'method': 'linear',
                      'mae_mean': 0.5 if (condition == 'random10' and linear_random10) else 3.0}]
        return pd.DataFrame(rows)

    def test_text_follows_numbers(self):
        text = main_findings(self.table(), CONDITIONS)
        self.assertIn('in all six test conditions', text)
        self.assertIn('interpolation remains the strongest method', text)
        text = main_findings(self.table(aux_wins=4, linear_random10=False), CONDITIONS)
        self.assertIn('in four of six test conditions', text)
        self.assertNotIn('in all six', text)
        self.assertIn('multivariate has the lowest mean MAE', text)


if __name__ == '__main__':
    unittest.main()
