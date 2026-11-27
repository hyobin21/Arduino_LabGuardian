"""Train and compare classical ML baselines on the generated scenarios.
Feature rows are scenario-level; splitting is already fixed by scenario_id.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib

LABELS = ["normal", "long_exposure", "night_exposure", "repeated_exposure", "high_alert_pattern"]

def longest_run(mask: np.ndarray) -> int:
    best = current = 0
    for v in mask:
        if v:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best

def count_rises(x: np.ndarray, threshold: float) -> int:
    above = x > threshold
    return int(np.sum(above[1:] & ~above[:-1]))

def extract_features(x16: np.ndarray) -> np.ndarray:
    x = x16.astype(np.float32, copy=False)
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
    dx = np.diff(x)
    # 24 hourly summaries preserve time-of-day structure without using 86,400 raw inputs.
    hourly = x[:(len(x)//3600)*3600].reshape(-1, 3600)
    hmean = hourly.mean(axis=1)
    hstd = hourly.std(axis=1)
    hmax = hourly.max(axis=1)
    stats = np.array([
        x.mean(), x.std(), x.min(), x.max(), *q,
        np.mean(x < -0.02), np.mean(x < 0),
        np.mean(x > 0.10), np.mean(x > 0.20), np.mean(x > 0.40),
        np.mean(x > 0.70), np.mean(x > 0.90), np.mean(x > 1.00),
        longest_run(x > 0.20), longest_run(x > 0.50), longest_run(x > 0.70),
        count_rises(x, 0.10), count_rises(x, 0.20), count_rises(x, 0.40),
        dx.mean(), dx.std(), np.quantile(np.abs(dx), 0.95),
        np.mean(np.abs(dx) > 0.01), np.mean(np.abs(dx) > 0.03),
    ], dtype=np.float32)
    return np.concatenate([stats, hmean, hstd, hmax]).astype(np.float32)

def load_features(root: Path):
    meta = pd.read_csv(root / "metadata.csv").sort_values("scenario_id")
    X = np.empty((len(meta), 31 + 72), dtype=np.float32)
    y = np.empty(len(meta), dtype=np.int64)
    for file in sorted((root / "data").glob("*.npz")):
        with np.load(file, allow_pickle=False) as z:
            curves, labels, ids = z["curve_norm"], z["labels"], z["scenario_ids"]
            for row, sid in enumerate(ids):
                X[int(sid)] = extract_features(curves[row])
                y[int(sid)] = int(labels[row])
    return meta, X, y

def main(root: Path, out: Path):
    meta, X, y = load_features(root)
    splits = meta.set_index("scenario_id").loc[np.arange(len(meta)), "split"].to_numpy()
    train, val, test = splits == "train", splits == "validation", splits == "test"
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=42),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=3.0, kernel="rbf",
            class_weight="balanced", probability=True, random_state=42)),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=250,
            learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X[train], y[train])
        pred = model.predict(X[val])
        results[name] = {
            "validation_accuracy": float(accuracy_score(y[val], pred)),
            "validation_balanced_accuracy": float(balanced_accuracy_score(y[val], pred)),
        }
        fitted[name] = model
        print(f"{name}: validation accuracy={results[name]['validation_accuracy']:.4f}")
    best_name = max(results, key=lambda k: results[k]["validation_balanced_accuracy"])
    best = fitted[best_name]
    test_pred = best.predict(X[test])
    report = {
        "selected_model_by_validation_balanced_accuracy": best_name,
        "validation_results": results,
        "test_accuracy": float(accuracy_score(y[test], test_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y[test], test_pred)),
        "test_classification_report": classification_report(y[test], test_pred,
            labels=list(range(5)), target_names=LABELS, output_dict=True, zero_division=0),
        "test_confusion_matrix": confusion_matrix(y[test], test_pred, labels=list(range(5))).tolist(),
        "warning": "Metrics measure performance on synthetic data only; they do not establish real-world gas detection performance."
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(best, out / "best_synthetic_pattern_model.joblib")
    print(f"Selected {best_name}; test accuracy={report['test_accuracy']:.4f}")
    print(f"Saved model and metrics in {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", nargs="?", default="LabGuardian_dataset_v1")
    p.add_argument("--out", default="model_output")
    a = p.parse_args()
    main(Path(a.dataset_dir), Path(a.out))
