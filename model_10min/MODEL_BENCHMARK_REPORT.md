# LabGuardian 10-minute v3 model benchmark

- Selected model: **HistGradientBoosting**
- Test accuracy: **0.9708**
- Test balanced accuracy: **0.9708**
- Test macro-F1: **0.9708**
- Normal false-alarm rate (synthetic test): **0.0000**
- High-alert recall (synthetic test): **0.9640**

## Validation comparison
| model                |   validation_accuracy |   validation_balanced_accuracy |   validation_macro_f1 |   validation_normal_false_alarm_rate |   validation_high_alert_recall |   fit_seconds |
|:---------------------|----------------------:|-------------------------------:|----------------------:|-------------------------------------:|-------------------------------:|--------------:|
| HistGradientBoosting |                0.9692 |                         0.9692 |              0.969116 |                                0.002 |                          0.978 |          6.74 |
| ExtraTrees           |                0.9508 |                         0.9508 |              0.950401 |                                0     |                          0.982 |          2.01 |

## Held-out test classification report
|                    |   precision |   recall |   f1-score |   support |
|:-------------------|------------:|---------:|-----------:|----------:|
| normal             |    0.998004 |   1      |   0.999001 |  500      |
| long_exposure      |    1        |   0.994  |   0.996991 |  500      |
| night_exposure     |    0.939453 |   0.962  |   0.950593 |  500      |
| repeated_exposure  |    0.95501  |   0.934  |   0.944388 |  500      |
| high_alert_pattern |    0.962076 |   0.964  |   0.963037 |  500      |
| accuracy           |    0.9708   |   0.9708 |   0.9708   |    0.9708 |
| macro avg          |    0.970909 |   0.9708 |   0.970802 | 2500      |
| weighted avg       |    0.970909 |   0.9708 |   0.970802 | 2500      |

## Confusion matrix
Rows=true, columns=predicted; order: normal, long_exposure, night_exposure, repeated_exposure, high_alert_pattern

[[500   0   0   0   0]
 [  0 497   2   1   0]
 [  0   0 481  11   8]
 [  1   0  21 467  11]
 [  0   0   8  10 482]]

## Interpretation and limitations
- Model selection uses validation macro-F1; final model is refit on train+validation.
- The test partition is held out until final evaluation.
- Every row is one independently generated 10-minute window.
- The model predicts a single dominant label; app-level consecutive-window merging is separate.
- Synthetic metrics do not show real-world gas detection accuracy or safety performance.