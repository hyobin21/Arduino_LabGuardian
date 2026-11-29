# Self-review: why v3 replaces the earlier 10-minute versions

## Problems found in the uploaded v1 project
1. The archived `model_10min/data` directory contains 49 NPZ files, not 50. IDs 600-699 are missing.
2. `benchmark_models.py` preallocates arrays with `np.empty` but does not check complete ID coverage. The missing 100 windows can therefore be represented by uninitialized memory. The old 92.8% test result must not be treated as valid.
3. The old model benchmark says it refits the selected model on train+validation, but the code actually predicts with the candidate fitted on train only.
4. Long and night event durations overlap substantially (long: 180-600s; night: 90-600s); amplitudes and waveforms overlap. The old confusion matrix confirms long/night confusion.
5. The high-alert class has a highly separated amplitude range from normal, so 100% recall on synthetic test data is not evidence of real alarm performance.
6. `timestep_labels` are generated but the benchmark evaluates only one class per entire window.

## Problems in the previous scaled v2 attempt
1. It mechanically multiplied the original event durations and start times by 1/144. Some hour-scale events became very short spikes in a 10-minute window.
2. That scaling does not preserve the intended morphology or useful 10-minute observation-window semantics.
3. The very high synthetic score was not enough to validate this generation design.

## v3 corrections
- Generate every 10-minute curve independently; do not slice 24-hour traces.
- Reuse the 24-hour generator's curve-shape/noise principles, but define event timings at a 10-minute scale rather than applying a blind time compression.
- Make the class definitions explicit and mutually exclusive for a single-label classifier.
- Store event spans and per-second labels separately from the window-level class.
- Strictly verify every scenario ID and NPZ/metadata label before model fitting.
- Select using validation macro-F1, refit on train+validation, and evaluate on the held-out test partition.
- Keep app-level adjacent-window merging out of the ML model.

## Remaining limitations
- Synthetic curves do not equal real MQ sensor measurements or ppm.
- The ADC transform is illustrative and needs measured calibration.
- Current samples select one sensor per window; simultaneous three-sensor fusion is not yet represented.
- A window classifier cannot infer how long an event continues beyond its own 10-minute input. App-level consecutive-window aggregation is required.
