# LabGuardian 10-minute model comparison

Selected model: **HistGradientBoosting**

## Validation comparison

| model                |   accuracy |   balanced_accuracy |   macro_f1 |   normal_false_alarm_rate |   high_alert_recall |   fit_seconds |
|:---------------------|-----------:|--------------------:|-----------:|--------------------------:|--------------------:|--------------:|
| HistGradientBoosting |     0.9688 |              0.9688 |   0.968731 |                     0.002 |               0.98  |       5.67979 |
| RandomForest         |     0.958  |              0.958  |   0.957821 |                     0.002 |               0.98  |       6.68613 |
| SVM_RBF              |     0.9576 |              0.9576 |   0.957448 |                     0.002 |               0.96  |      26.3927  |
| ExtraTrees           |     0.9544 |              0.9544 |   0.954114 |                     0.002 |               0.984 |       3.49874 |

## Final test result

- Accuracy: 0.9692
- Balanced accuracy: 0.9692
- Macro-F1: 0.9692
- Normal false-alarm rate: 0.0020
- High-alert recall: 0.9560

## Confusion matrix

Rows=true class; columns=predicted class.

[[499   0   1   0   0]
 [  0 498   2   0   0]
 [  0   0 481  15   4]
 [  1   0  20 467  12]
 [  0   0  13   9 478]]

Synthetic benchmark only. Not real-world gas detection accuracy or certified safety performance.