"""Official Jena downloads, interval-aware aggregation, and chronological windows."""
import hashlib
import io
import json
import urllib.request
import zipfile
import ssl
import certifi

import numpy as np
import pandas as pd

from .config import DATA, FIRST_YEAR, LAST_YEAR, TEST_YEAR, TRAIN_YEARS, VALIDATION_YEAR, WINDOW
from .paths import MANIFEST, PROCESSED, RESULTS, ROOT, guard_processed_data, guard_published

COLS = ['T (degC)', 'p (mbar)', 'rh (%)', 'wv (m/s)']


def check_zip(content, name):
    # ZipFile.testzip() reports a corrupted member by returning its name; it does not raise.
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        bad = archive.testzip()
    if bad is not None:
        raise zipfile.BadZipFile(f'{name}: corrupted member {bad}')


def verify_raw():
    """Check local raw archives against the recorded SHA256 manifest, if one exists."""
    if not MANIFEST.exists():
        return
    for entry in json.loads(MANIFEST.read_text()):
        path = ROOT / 'data/raw' / entry['url'].rsplit('/', 1)[-1]
        if not path.exists():
            raise FileNotFoundError(f'{path.name} missing; run download first')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'{path.name} does not match the SHA256 in {MANIFEST.name}')


def download():
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for half in 'ab':
            name = f'mpi_roof_{year}{half}.zip'
            url = 'https://www.bgc-jena.mpg.de/wetter/data/' + name
            path = raw / name
            if not path.exists():
                with urllib.request.urlopen(url, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as response:
                    content = response.read()
                check_zip(content, name)
                path.write_bytes(content)
            manifest.append({'url': url, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            print(name, flush=True)
    if MANIFEST.exists():
        # Keep the recorded manifest; a changed upstream file must be noticed, not silently re-recorded.
        verify_raw()
    else:
        MANIFEST.write_text(json.dumps(manifest, indent=2))


def hourly_frame(frame):
    dates = pd.to_datetime(frame['Date Time'], dayfirst=True)
    values = frame[COLS].apply(pd.to_numeric, errors='coerce').copy()
    values.index = pd.DatetimeIndex(dates)
    # Reject all occurrences of duplicate timestamps rather than choosing one.
    duplicates = int(values.index.duplicated(keep=False).sum())
    values = values[~values.index.duplicated(keep=False)].sort_index()
    on_grid = (values.index.minute % 10 == 0) & (values.index.second == 0)
    off_grid = int((~on_grid).sum())
    values = values[on_grid]
    # Broad physical validity checks, not removal of meteorological extremes.
    valid = ((values.iloc[:, 0] > -100) & (values.iloc[:, 0] < 60)
             & (values.iloc[:, 1] > 500) & (values.iloc[:, 1] < 1100)
             & values.iloc[:, 2].between(0, 100) & values.iloc[:, 3].between(0, 100))
    # Counts rows failing any check, including values that were already NaN after
    # numeric coercion (blank or non-numeric fields), not only out-of-range values.
    invalid = int((~valid).sum())
    values.loc[~valid] = np.nan
    # Timestamp labels the END of a 10-minute interval (station documentation).
    values.index = values.index - pd.Timedelta(minutes=10)
    counts = values.resample('h').count()
    hourly = values.resample('h').mean().where(counts.eq(DATA['valid_readings_per_hour']))
    index = pd.date_range(f'{FIRST_YEAR}-01-01', f'{LAST_YEAR}-12-31 23:00', freq='h')
    hourly = hourly.reindex(index)
    return hourly, {'duplicate_rows_rejected': duplicates, 'off_grid_rows_rejected': off_grid,
                    'invalid_rows': invalid}


def windows(frame, stride, length=WINDOW):
    xs, dates = [], []
    for start in range(0, len(frame) - length + 1, stride):
        chunk = frame.iloc[start:start+length]
        if np.isfinite(chunk.to_numpy()).all():
            xs.append(chunk.to_numpy(dtype=np.float32))
            dates.append(chunk.index.to_numpy())
    if not xs:
        raise ValueError('No complete windows; inspect data audit')
    return np.stack(xs), np.stack(dates)


SEASONS = ['DJF', 'MAM', 'JJA', 'SON']


def coverage_table(splits, retained_dates):
    """Hours, valid hours and retained-window hours per split and meteorological season.

    Seasons use a season year: December belongs to the following year's DJF, so
    DJF 2015 is December 2014 to February 2015. A winter that crosses a split
    boundary (December 2014 in train, January-February 2015 in validation)
    therefore appears once in each split, each row covering only its own months.
    """
    rows = []
    for split, frame in splits.items():
        retained = pd.DatetimeIndex(np.unique(retained_dates[split]))
        index = frame.index
        season = index.month % 12 // 3
        season_year = index.year + (index.month == 12)
        for (year, s), group in frame.groupby([season_year, season]):
            rows.append({'split': split, 'season_year': int(year), 'season': SEASONS[s],
                         'first_hour': group.index.min().strftime('%Y-%m-%d %H:%M'),
                         'last_hour': group.index.max().strftime('%Y-%m-%d %H:%M'),
                         'hours': len(group), 'valid_hours': int(group.notna().all(axis=1).sum()),
                         'retained_window_hours': int(group.index.isin(retained).sum())})
    return pd.DataFrame(rows)


def split_frames(hourly):
    return {'train': hourly.loc[str(TRAIN_YEARS[0]):str(TRAIN_YEARS[-1])],
            'validation': hourly.loc[str(VALIDATION_YEAR)], 'test': hourly.loc[str(TEST_YEAR)]}


def coverage():
    """Rebuild coverage.csv in the output directory from existing processed files without rewriting them.

    Re-running prepare() would rewrite train/validation/test .npz files and change
    their SHA256 (zip metadata), breaking comparison with results/final_protocol.json.
    """
    guard_published('overwrite the coverage table')
    out = PROCESSED
    hourly = pd.read_csv(out / 'hourly.csv', index_col=0, parse_dates=True)
    dates = {}
    for split in ['train', 'validation', 'test']:
        with np.load(out / f'{split}.npz') as data:
            dates[split] = data['dates']
    table = coverage_table(split_frames(hourly), dates)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / 'coverage.csv', index=False)
    print(table.to_string(index=False))


def prepare():
    guard_published('rewrite the data audit and coverage table')
    guard_processed_data()
    verify_raw()
    frames = []
    for path in sorted((ROOT / 'data/raw').glob('mpi_roof_*.zip')):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.lower().endswith('.csv'):
                    frames.append(pd.read_csv(archive.open(name), encoding='latin1'))
    expected = 2 * (LAST_YEAR - FIRST_YEAR + 1)
    if len(frames) != expected:
        raise ValueError(f'Expected {expected} half-year source files; run download first')
    hourly, audit = hourly_frame(pd.concat(frames, ignore_index=True))
    out = PROCESSED
    out.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(out / 'hourly.csv', index_label='time')
    splits = split_frames(hourly)
    train = splits['train'].dropna().to_numpy()
    mean, std = train.mean(0), train.std(0)
    np.savez(out / 'scaler.npz', mean=mean, std=std)
    retained_dates = {}
    for split, frame in splits.items():
        x, dates = windows(frame, DATA['train_stride_hours'] if split == 'train' else DATA['evaluation_stride_hours'])
        np.savez_compressed(out / f'{split}.npz', x=x, dates=dates)
        audit[split + '_windows'] = len(x)
        retained_dates[split] = dates
    RESULTS.mkdir(parents=True, exist_ok=True)
    coverage_table(splits, retained_dates).to_csv(RESULTS / 'coverage.csv', index=False)
    (RESULTS / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['download', 'prepare', 'coverage'])
    args = parser.parse_args()
    {'download': download, 'prepare': prepare, 'coverage': coverage}[args.command]()
