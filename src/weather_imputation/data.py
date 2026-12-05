"""Official Jena downloads, interval-aware aggregation, and chronological windows."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import ssl
import certifi

import numpy as np
import pandas as pd

COLS = ['T (degC)', 'p (mbar)', 'rh (%)', 'wv (m/s)']
ROOT = Path(__file__).resolve().parents[2]


def download():
    raw = ROOT / 'data/raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for year in range(2009, 2017):
        for half in 'ab':
            name = f'mpi_roof_{year}{half}.zip'
            url = 'https://www.bgc-jena.mpg.de/wetter/data/' + name
            path = raw / name
            if not path.exists():
                with urllib.request.urlopen(url, timeout=300, context=ssl.create_default_context(cafile=certifi.where())) as response:
                    content = response.read()
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    archive.testzip()
                path.write_bytes(content)
            manifest.append({'url': url, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            print(name, flush=True)
    (ROOT / 'results/data_manifest.json').write_text(json.dumps(manifest, indent=2))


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
    invalid = int((~valid).sum())
    values.loc[~valid] = np.nan
    # Timestamp labels the END of a 10-minute interval (station documentation).
    values.index = values.index - pd.Timedelta(minutes=10)
    counts = values.resample('h').count()
    hourly = values.resample('h').mean().where(counts.eq(6))
    index = pd.date_range('2009-01-01', '2016-12-31 23:00', freq='h')
    hourly = hourly.reindex(index)
    return hourly, {'duplicate_rows_rejected': duplicates, 'off_grid_rows_rejected': off_grid,
                    'invalid_rows': invalid}


def windows(frame, stride):
    xs, dates = [], []
    for start in range(0, len(frame) - 167, stride):
        chunk = frame.iloc[start:start+168]
        if np.isfinite(chunk.to_numpy()).all():
            xs.append(chunk.to_numpy(dtype=np.float32))
            dates.append(chunk.index.to_numpy())
    if not xs:
        raise ValueError('No complete windows; inspect data audit')
    return np.stack(xs), np.stack(dates)


def prepare():
    frames = []
    for path in sorted((ROOT / 'data/raw').glob('mpi_roof_*.zip')):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.lower().endswith('.csv'):
                    frames.append(pd.read_csv(archive.open(name), encoding='latin1'))
    if len(frames) != 16:
        raise ValueError('Expected 16 half-year source files; run download first')
    hourly, audit = hourly_frame(pd.concat(frames, ignore_index=True))
    out = ROOT / 'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(out / 'hourly.csv', index_label='time')
    splits = {'train': hourly.loc['2009':'2014'], 'validation': hourly.loc['2015'], 'test': hourly.loc['2016']}
    train = splits['train'].dropna().to_numpy()
    mean, std = train.mean(0), train.std(0)
    np.savez(out / 'scaler.npz', mean=mean, std=std)
    retention = []
    for split, frame in splits.items():
        x, dates = windows(frame, 24 if split == 'train' else 168)
        np.savez_compressed(out / f'{split}.npz', x=x, dates=dates)
        audit[split + '_windows'] = len(x)
        retained = pd.DatetimeIndex(np.unique(dates))
        for (year, season), group in frame.groupby([frame.index.year, (frame.index.month % 12 // 3)]):
            retention.append({'split': split, 'year': year, 'season': ['DJF','MAM','JJA','SON'][season],
                              'hours': len(group), 'valid_hours': int(group.notna().all(axis=1).sum()),
                              'retained_window_hours': int(group.index.isin(retained).sum())})
    pd.DataFrame(retention).to_csv(ROOT / 'results/coverage.csv', index=False)
    (ROOT / 'results/data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['download', 'prepare'])
    args = parser.parse_args()
    download() if args.command == 'download' else prepare()
