# Implementation roadmap

Keep the project focused on a controlled comparison, not architectural novelty.
The configuration is a starting point, not selected hyperparameters.

1. **Data audit and preparation.** Download data from an identified source; record
   source, checksum, units, timestamps, missing-value conventions, and duplicate
   handling. Validate the ten-minute grid before hourly aggregation. Implement
   chronological windows and training-only scaling. Export coverage by year and
   season. Do not commit raw data or the original proposal automatically.
2. **Classical baseline experiment.** Fit month-by-hour climatology on training
   data, with a documented fallback for absent bins. Interpolate using only visible
   temperatures, nearest-value extension at window edges. Save fixed validation
   masks and evaluate all six conditions in physical units.
3. **Small Transformer.** Add masked values, availability indicators, position,
   and calendar encodings. Optimize only hidden temperatures; mix random and block
   masks during training. Add temperature-only ablation, validation early stopping,
   best-checkpoint saving, and a small CPU smoke run.
4. **Proposal comparisons.** Add a per-window GP on time with periodic (24-hour)
   plus RBF kernel, fit using visible values only; add SAITS with equivalent
   available inputs and masks. Keep tuning modest and record compute cost.
5. **Final evaluation.** Freeze settings before test evaluation. Run three neural
   training seeds with identical evaluation masks. Aggregate absolute/squared
   errors over hidden positions before calculating MAE/RMSE; then summarize seed
   variability. Save configuration, data version, masks, and runtime.
6. **Course submission.** Prepare a compact method-comparison table, missingness
   sensitivity plot, representative reconstructions, and limitations. Decide the
   final report length from course requirements and the TA's actual report;
   no page count is inferred from the reference repository README.

## Completion criteria

Reproducible data-to-results commands, no split or target leakage, observed values
preserved, fair shared masks, real measured results, and a clear explanation of
when auxiliary sensors help (including negative results).

## Completion record

All six stages completed on real Jena observations. Nine neural training runs,
18 classical results per split, and 54 neural results per split are recorded.
The 2016 test year was scored once after checkpoint/configuration freezing.
Ten correctness checks passed. Frozen file hashes, finite metrics, shared mask
counts, and result-row counts were verified after evaluation.

See results/README.md for measured conclusions, comparison tables, figures,
training budgets, and limitations. No synthetic-data scores are presented as
experimental performance. No large hyperparameter sweep or extra stations were added.
