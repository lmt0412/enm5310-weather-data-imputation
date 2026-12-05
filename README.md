# enm5310-weather-data-imputation

Transformer-Based Reconstruction of Missing Meteorological Observations  
ENM 5310 course project

## Research question

When reconstructing missing temperature observations offline, do attention and
simultaneous pressure, humidity, and wind-speed measurements improve on
interpolation, particularly during continuous outages?

## Status

Complete real-data experiment: audited Jena preprocessing, six missingness
conditions, climatology/linear/GP baselines, multivariate Transformer,
temperature-only ablation, and SAITS. Each neural model was trained with three
seeds. Thirteen correctness checks pass; final artifacts were checked for shared mask
counts, finite metrics, and unchanged frozen protocol hashes.

**[Read the measured results, tables, and reconstruction figures](results/README.md).**
On 2016 test data, linear interpolation has the lowest mean MAE at 10% random
missingness (0.271°C). At 24-hour outages, MAE is 2.837°C for linear interpolation,
1.834°C for GP, 1.018°C for the multivariate Transformer, and 0.899°C for SAITS.
Auxiliary variables improve the Transformer's mean MAE in all six conditions.
These findings apply to this station and artificial-gap protocol.

## Scope

One station, four variables, hourly observations, and one small bidirectional
Transformer. Compare a multivariate model with a temperature-only ablation.
Start with training-set climatology and linear interpolation; implement the
proposal's periodic-plus-RBF Gaussian process and SAITS comparisons in a later
phase. Removing either comparison from the final submission requires discussion
with the TA. No new architecture, large hyperparameter search, deployment, or
multi-station study is planned.

## Experimental protocol

- Jena Beutenberg record, 2009–2016. Temperature is the only masked variable.
- Hourly means require all six valid ten-minute readings for all four variables.
- Chronological split: train 2009–2014, validation 2015, test 2016.
- Complete 168-hour windows; training stride 24 hours, validation/test stride
  168 hours. No window crosses a split boundary.
- Fit normalization and climatology on training data only. Exclude temperature-
  derived variables such as dew point.
- Random deletion: 10%, 30%, 50%. Block deletion: 6, 12, 24 hours, approximately
  30% missing. Report actual missing fractions.
- Resample training masks each epoch. Freeze validation/test masks and share
  them across methods. Select settings on validation; reserve test for final runs.
- Report hidden-position MAE and RMSE in degrees Celsius, three-seed variability,
  runtime, and example reconstructions. Preserve observed temperatures.
- Report retained coverage by year and season. Artificial gaps and complete-window
  selection limit conclusions about real failures and other stations.

The block sampler separates blocks by at least one visible point so a nominal
6-hour outage cannot accidentally become a 12-hour outage. Window-edge gaps are
allowed; the interpolation baseline will use nearest visible values at edges and
report this convention.

## Repository layout

- `configs/experiment.json`: pre-test configuration snapshot; its status text records the pre-test stage. Final completion is recorded in results/.
- `src/weather_imputation/`: data, baselines, neural training, masking, and evaluation utilities.
- `tests/`: checks of scientific invariants.
- `docs/roadmap.md`: staged implementation and acceptance criteria.
- `data/`: local data location; datasets are excluded from Git.
- `results/`: measured tables, training histories, protocol hashes, and figures.

## Run the current checks

Python 3.10 was used; install requirements-lock.txt in a virtual environment first.

```bash
git clone https://github.com/lmt0412/enm5310-weather-data-imputation.git
cd enm5310-weather-data-imputation
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The commands below reproduce the full experiment. Raw data and checkpoints are excluded from Git.

## References

- Data source: [Jena Beutenberg weather station](https://www.bgc-jena.mpg.de/wetter/).
- [TA's ENM 5310 project](https://github.com/skoohy/FNO): reference for project
  scale and presentation, not the model or task. No code has been copied.
- Du et al. (2023), SAITS: Self-Attention-based Imputation for Time Series,
  Expert Systems with Applications 219, 119619.
- Vaswani et al. (2017), Attention Is All You Need.


## Data and baseline commands

Install requirements.txt, then run with PYTHONPATH=src:

```bash
python -m weather_imputation.data download
python -m weather_imputation.data prepare
python -m weather_imputation.experiment
```

Official MPI data are CC BY 4.0; attribution: Max Planck Institute for
Biogeochemistry, Beutenberg rooftop station, source links and SHA256 in
results/data_manifest.json. End-of-interval timestamps in CET are shifted ten
minutes before left-closed hourly aggregation. All duplicate occurrences are
rejected conservatively; nonfinite/sentinel values and broad physical invalidity
are excluded, with counts in the audit (`invalid_rows` also counts fields that
were blank or non-numeric before coercion). Missing hours remain on the grid.
Coverage is reported before and after complete-window selection, by split and
meteorological season; December belongs to the following year's DJF, so a winter
crossing a split boundary appears once per split. `download` and `prepare` check
raw archives against the recorded SHA256 manifest.

To rebuild only `results/coverage.csv` from existing processed files (without
rewriting the hashed `.npz` files), run:

```bash
PYTHONPATH=src python -m weather_imputation.data coverage
```

## Neural implementation

Two-layer, 64-dimensional, four-head Transformer (128-wide feed-forward layers)
uses measurements, availability, learned within-window positions, and cyclic
hour/year encodings. The temperature-only ablation gets identical calendar inputs.
Training masks are drawn uniformly from the six evaluation regimes each epoch.
AdamW: learning rate 0.001, batch size 32, maximum 40 epochs, gradient clipping 1,
patience 7. Select checkpoints by mean validation RMSE across six conditions.

SAITS uses the official PyPOTS BackboneSAITS, with two layers per attention block,
the same width/heads and calendar channels always observed. It retains SAITS's
observed reconstruction + masked imputation MAE objective (equal weights), while
the Transformer uses hidden-temperature MSE. These objectives differ and are
reported explicitly. No auxiliary variables are artificially hidden.

```bash
PYTHONPATH=src python -m weather_imputation.neural train --kind multivariate --seed 0
PYTHONPATH=src python -m weather_imputation.neural train --kind temperature_only --seed 0
PYTHONPATH=src python -m weather_imputation.neural train --kind saits --seed 0
# Repeat for seeds 1 and 2 before evaluation.
PYTHONPATH=src python -m weather_imputation.neural evaluate --split validation
PYTHONPATH=src python -m weather_imputation.experiment --gp
```

A `--smoke --epochs 1` run uses 32 real training windows only to check execution;
its scores must not be presented as full experimental results. Unit tests use
synthetic inputs for correctness, never for measured model performance.

## Reproduce the full experiment

Python 3.10 was used. Create a fresh virtual environment and install
`requirements-lock.txt` to reproduce the measured package versions (the shorter
`requirements.txt` lists direct dependencies). From the repository root:

```bash
PYTHONPATH=src python scripts/run_experiment.py data
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/run_experiment.py validation
# Inspect validation artifacts and freeze settings before proceeding:
PYTHONPATH=src python scripts/run_experiment.py final
```

The final command records checkpoint/configuration hashes before test evaluation
and refuses to evaluate the same checkpoints twice. The committed
`results/final_protocol.json` describes the published run; a fresh reproduction
with newly trained checkpoints proceeds and overwrites it with its own record.
It generates metric CSVs, a result summary, and figures.
Training uses CPU by default; the neural CLI supports `--device mps` on Apple
Silicon. Training hardware is recorded in each run. Numerical trajectories may
differ across CPU/Metal and library versions even with the same seed.

## Output conventions

Metrics and error bars refer only to artificially hidden temperature positions.
Saved prediction arrays are raw model predictions; use
`weather_imputation.metrics.complete_record` to fill only hidden positions and
preserve observations. Reconstruction figures display model curves only within
the gaps. Runtime columns in metric tables measure prediction (including GP
per-window fitting), while training runtimes live in per-run JSON histories.

The recorded experiment used CPU for multivariate seed 0 and Metal for the
remaining neural training runs, with CPU evaluation for all models. Re-running
the protocol on one backend is supported; exact numerical reproduction across
backends is not guaranteed.

## Additional limitations

These were identified after the test year was frozen. The published evaluation
is left unchanged and they are recorded here instead.

- Validation and test masks use the same seeds (`5310 + window index`), so window
  *i* of 2015 and window *i* of 2016 share a missingness pattern. Checkpoints were
  selected on the validation masks. Training masks are resampled every batch, so
  the effect is expected to be small, but the two splits are not independent in
  mask draws.
- GP fitting suppresses all warnings, so the number of windows whose kernel
  optimisation did not converge was not recorded.
- All occurrences of duplicated timestamps are rejected, including duplicates
  that may be identical copies. This may remove otherwise complete windows;
  whether the duplicates are identical was not checked. 2015 and 2016 retain 51
  and 50 evaluation windows.
- Since publication, the source files have changed (bug fixes and formatting, no
  change to evaluation logic), so their SHA256 values differ from those recorded
  in `results/final_protocol.json`. Commit `618635e` preserves the published
  implementation. Its copies of `__init__.py`, `masking.py`, and `metrics.py`
  omit one trailing newline present in the original local files whose SHA256
  values were recorded; that whitespace difference does not change computation.
  The historical hash record has been retained unchanged.
