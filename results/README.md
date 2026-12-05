# Experimental results

Real Jena observations, with artificial temperature gaps. This is offline reconstruction.
The 2016 test year was evaluated after freezing configurations and checkpoints.
Neural values are mean ± sample standard deviation over three training seeds, using the same fixed masks.
Classical baselines are deterministic and have no training-seed SD.

| Condition | Method | MAE (°C) | RMSE (°C) |
|---|---|---:|---:|
| block12 | climatology | 3.561 | 4.479 |
| block12 | gp | 1.251 | 1.732 |
| block12 | linear | 1.818 | 2.563 |
| block12 | multivariate | 0.746 ± 0.011 | 0.976 ± 0.026 |
| block12 | saits | 0.598 ± 0.011 | 0.776 ± 0.011 |
| block12 | temperature_only | 1.055 ± 0.011 | 1.400 ± 0.017 |
| block24 | climatology | 3.356 | 4.244 |
| block24 | gp | 1.834 | 2.556 |
| block24 | linear | 2.837 | 4.024 |
| block24 | multivariate | 1.018 ± 0.044 | 1.346 ± 0.080 |
| block24 | saits | 0.899 ± 0.019 | 1.200 ± 0.034 |
| block24 | temperature_only | 1.419 ± 0.025 | 1.930 ± 0.029 |
| block6 | climatology | 3.418 | 4.315 |
| block6 | gp | 0.710 | 0.987 |
| block6 | linear | 0.879 | 1.247 |
| block6 | multivariate | 0.585 ± 0.011 | 0.765 ± 0.015 |
| block6 | saits | 0.438 ± 0.006 | 0.583 ± 0.008 |
| block6 | temperature_only | 0.742 ± 0.011 | 0.993 ± 0.023 |
| random10 | climatology | 3.252 | 4.160 |
| random10 | gp | 0.297 | 0.438 |
| random10 | linear | 0.271 | 0.412 |
| random10 | multivariate | 0.429 ± 0.027 | 0.559 ± 0.038 |
| random10 | saits | 0.292 ± 0.005 | 0.380 ± 0.005 |
| random10 | temperature_only | 0.479 ± 0.012 | 0.658 ± 0.029 |
| random30 | climatology | 3.255 | 4.138 |
| random30 | gp | 0.396 | 0.649 |
| random30 | linear | 0.327 | 0.510 |
| random30 | multivariate | 0.431 ± 0.029 | 0.565 ± 0.034 |
| random30 | saits | 0.303 ± 0.009 | 0.398 ± 0.007 |
| random30 | temperature_only | 0.518 ± 0.012 | 0.713 ± 0.027 |
| random50 | climatology | 3.313 | 4.206 |
| random50 | gp | 0.470 | 0.750 |
| random50 | linear | 0.495 | 0.839 |
| random50 | multivariate | 0.456 ± 0.029 | 0.605 ± 0.029 |
| random50 | saits | 0.329 ± 0.005 | 0.439 ± 0.003 |
| random50 | temperature_only | 0.569 ± 0.008 | 0.782 ± 0.023 |

![Test MAE](test_mae.png)

![Reconstruction examples](reconstructions.png)

## Interpretation and limits

Compare methods separately under each missingness regime; good random-gap performance does not establish robustness to outages. The temperature-only ablation tests auxiliary-variable value with identical calendar information. Seed variability is training variability, not a confidence interval for station-to-station generalization. One fixed evaluation mask per window/condition is used; uncertainty over missingness patterns is not estimated.

Complete-window selection favors periods with available auxiliary sensors. See coverage.csv for year/season retention. Sensor failures may also remove auxiliary channels; those cases are outside this experiment. Hyperparameters were kept modest with one configuration, early stopping on validation, and no large sweep. A negative result for a neural model remains an empirical result under this training budget.

SAITS retains its MAE reconstruction/imputation objective; Transformer uses masked MSE. Their training objectives and parameter counts differ. GP optimizes a periodic-plus-RBF-plus-noise kernel per window with no optimizer restarts; local optima and convergence bounds remain possible. Timing columns distinguish inference from training logs; GP inference includes per-window fitting.

## Reproducibility artifacts

Source URLs/checksums: data_manifest.json. Cleaning audit: data_audit.json. Protocol/checkpoint hashes: final_protocol.json. Per-run training history and runtime: training_*.json. All metrics: all_metrics.csv. Frozen masks and checkpoints are local, excluded from Git; regenerate using documented commands and seeds.

## Main findings

Lowest mean MAE by condition: block12: saits; block24: saits; block6: saits; random10: linear; random30: saits; random50: saits.

The multivariate Transformer has lower mean MAE than its temperature-only ablation in all six test conditions. This supports auxiliary-sensor value under this specific protocol, not a universal guarantee. At 10% random missingness, interpolation remains the strongest method; its advantage does not extend to long outages. Neural methods do not recover every extreme correctly, as the fixed reconstruction examples show.

## Training budget

| Method | Seed | Backend | Parameters | Epochs | Best epoch | Seconds |
|---|---:|---|---:|---:|---:|---:|
| multivariate | 0 | cpu | 78593 | 40 | 38 | 226.0 |
| multivariate | 1 | mps | 78593 | 40 | 39 | 82.4 |
| multivariate | 2 | mps | 78593 | 40 | 34 | 79.2 |
| saits | 0 | mps | 137568 | 40 | 40 | 246.6 |
| saits | 1 | mps | 137568 | 40 | 38 | 263.9 |
| saits | 2 | mps | 137568 | 40 | 39 | 218.3 |
| temperature_only | 0 | mps | 78209 | 40 | 40 | 80.2 |
| temperature_only | 1 | mps | 78209 | 40 | 38 | 93.0 |
| temperature_only | 2 | mps | 78209 | 40 | 38 | 88.1 |

Training runtimes across CPU and Metal are not directly comparable. All reported inference timings use CPU.
