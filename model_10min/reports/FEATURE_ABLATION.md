# Feature ablation: time-of-day context

The final model uses the window start time because `night_exposure` is, by definition, time-dependent.

A controlled ablation was run with the same train/test split and the same HistGradientBoosting settings, but with the two `sin_clock` / `cos_clock` features removed. Sensor identity and curve features were retained.

| Input | Test accuracy | Test Macro-F1 | Night-exposure recall |
|---|---:|---:|---:|
| Curve + sensor + clock (final model) | 0.9708 | 0.9708 | 0.9620 |
| Curve + sensor (clock removed) | 0.9536 | 0.9536 | 0.9020 |

Interpretation:
- Time context improves nighttime-window recognition, which is expected because the night class is constrained to 22:00–06:00.
- Without clock features, the model still recognizes 90.2% of night-exposure test windows. Therefore, the prediction is not based on clock time alone.
- The clock is an explicit deployment input. If the real app cannot supply trustworthy local timestamps, the model must be retrained without clock context or the night label must be redesigned.
