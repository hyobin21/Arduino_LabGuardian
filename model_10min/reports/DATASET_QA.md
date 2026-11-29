# Dataset QA summary

- Total windows: 25,000
- Points/window: 600 (1 Hz)
- Total time-series points: 15,000,000
- Baseline ADC range: 145.01–304.99 (illustrative mapping only)
- Sensors represented: mq135, mq3, mq9

## Per-class split counts
| pattern_label      |   test |   train |   validation |
|:-------------------|-------:|--------:|-------------:|
| high_alert_pattern |    500 |    4000 |          500 |
| long_exposure      |    500 |    4000 |          500 |
| night_exposure     |    500 |    4000 |          500 |
| normal             |    500 |    4000 |          500 |
| repeated_exposure  |    500 |    4000 |          500 |

## Per-class curve/event summaries
| pattern_label      |   windows |   event_count_mean |   curve_peak_mean |   curve_peak_min |   curve_peak_max |
|:-------------------|----------:|-------------------:|------------------:|-----------------:|-----------------:|
| high_alert_pattern |      5000 |              1.258 |             1.154 |            0.73  |            1.55  |
| long_exposure      |      5000 |              1.352 |             0.801 |            0.354 |            1.402 |
| night_exposure     |      5000 |              1.254 |             0.625 |            0.188 |            1.55  |
| normal             |      5000 |              0     |             0.185 |           -0.039 |            0.652 |
| repeated_exposure  |      5000 |              2.984 |             0.738 |            0.222 |            1.55  |

All values are synthetic and do not represent ppm or validated sensor performance.