
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


CLASSES = [
    "normal",
    "long_exposure",
    "night_exposure",
    "repeated_exposure",
    "high_alert_pattern",
]

LABEL_TO_ID = {
    name: i for i, name in enumerate(CLASSES)
}


def load_data(root):
    print("[1/5] 데이터 불러오는 중...", flush=True)

    meta = pd.read_csv(
        root / "metadata.csv"
    ).sort_values("scenario_id").reset_index(drop=True)

    n = len(meta)

    curves = np.empty(
        (n, 600), dtype=np.float32
    )
    labels = np.empty(
        n, dtype=np.int64
    )

    seen = np.zeros(n, dtype=bool)

    for path in sorted(
        (root / "data").glob("windows_*.npz")
    ):
        with np.load(path, allow_pickle=False) as z:
            ids = z["scenario_ids"].astype(int)

            if np.any(ids < 0) or np.any(ids >= n):
                raise ValueError(
                    f"잘못된 scenario ID: {path.name}"
                )

            if seen[ids].any():
                raise ValueError(
                    f"중복 데이터 발견: {path.name}"
                )

            curves[ids] = z["curve_norm"].astype(
                np.float32
            )
            labels[ids] = z["labels"].astype(
                np.int64
            )
            seen[ids] = True

    if not seen.all():
        missing = np.where(~seen)[0]
        raise ValueError(
            f"누락된 데이터 ID: {missing[:20]}"
        )

    expected_labels = meta["pattern_label"].map(
        LABEL_TO_ID
    ).to_numpy()

    if not np.array_equal(labels, expected_labels):
        raise ValueError(
            "NPZ 라벨과 metadata.csv 라벨이 일치하지 않습니다."
        )

    print(
        f"데이터 확인 완료: {n:,}개 곡선",
        flush=True
    )

    return meta, curves, labels


def longest_run_batch(x, threshold):
    out = np.zeros(
        len(x), dtype=np.float32
    )

    mask = x > threshold

    for i in range(len(x)):
        z = np.diff(
            np.r_[0, mask[i].astype(np.int8), 0]
        )

        starts = np.flatnonzero(z == 1)
        ends = np.flatnonzero(z == -1)

        if len(starts):
            out[i] = (ends - starts).max()

    return out


def make_features(curves, clock_seconds):
    print("[2/5] 특징 추출 중...", flush=True)

    x = np.asarray(curves, dtype=np.float32)

    n = len(x)
    dx = np.diff(x, axis=1)

    q = np.quantile(
        x,
        [.01, .05, .25, .50, .75, .90, .95, .99],
        axis=1
    ).T

    stats = np.column_stack([
        x.mean(1),
        x.std(1),
        x.min(1),
        x.max(1),
        q,

        np.mean(x < -.02, 1),
        np.mean(x < 0, 1),
        np.mean(x > .10, 1),
        np.mean(x > .20, 1),
        np.mean(x > .40, 1),
        np.mean(x > .70, 1),
        np.mean(x > .90, 1),
        np.mean(x > 1., 1),

        longest_run_batch(x, .20),
        longest_run_batch(x, .50),
        longest_run_batch(x, .70),

        np.sum(
            (x[:, 1:] > .10) &
            (x[:, :-1] <= .10), 1
        ),
        np.sum(
            (x[:, 1:] > .20) &
            (x[:, :-1] <= .20), 1
        ),
        np.sum(
            (x[:, 1:] > .40) &
            (x[:, :-1] <= .40), 1
        ),

        dx.mean(1),
        dx.std(1),
        np.quantile(np.abs(dx), .95, axis=1),
        np.mean(np.abs(dx) > .01, 1),
        np.mean(np.abs(dx) > .03, 1),
    ]).astype(np.float32)

    # 10초 단위 평균 및 표준편차
    seg = x.reshape(n, 60, 10)

    local = np.concatenate([
        seg.mean(2),
        seg.std(2)
    ], axis=1)

    # 1분 단위 평균, 표준편차, 최댓값
    mins = x.reshape(n, 10, 60)

    minute = np.concatenate([
        mins.mean(2),
        mins.std(2),
        mins.max(2)
    ], axis=1)

    # 시간 정보: 하루 주기를 sin/cos로 변환
    phase = (
        2 * np.pi *
        np.asarray(clock_seconds, dtype=np.float32)
        / 86400.
    )

    clock = np.column_stack([
        np.sin(phase),
        np.cos(phase)
    ]).astype(np.float32)

    features = np.concatenate([
        local,
        stats,
        minute,
        clock
    ], axis=1).astype(np.float32)

    print(
        f"특징 추출 완료: {features.shape[1]}개 특성",
        flush=True
    )

    return features


def build_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        ),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=3.0,
                gamma="scale",
                cache_size=1000,
                class_weight="balanced",
            )),
        ]),
    }


def main(root, out):
    start_all = time.time()

    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    meta, curves, y = load_data(root)

    X = make_features(
        curves,
        meta["window_start_clock_seconds"].to_numpy()
    )

    split = meta["split"].to_numpy()

    train = split == "train"
    val = split == "validation"
    test = split == "test"

    X_train, y_train = X[train], y[train]
    X_val, y_val = X[val], y[val]

    models = build_models()

    results = []
    fitted_models = {}

    print("\n[3/5] 모델 비교 시작", flush=True)

    for name, model in models.items():
        print(
            f"\n학습 중: {name}",
            flush=True
        )

        t0 = time.time()

        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                y_val,
                val_pred,
                labels=np.arange(5),
                zero_division=0,
            )
        )

        normal_false_alarm = np.mean(
            val_pred[y_val == 0] != 0
        )

        result = {
            "model": name,
            "accuracy": accuracy_score(
                y_val, val_pred
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_val, val_pred
            ),
            "macro_f1": f1.mean(),
            "normal_false_alarm_rate": normal_false_alarm,
            "high_alert_recall": recall[4],
            "fit_seconds": time.time() - t0,
        }

        results.append(result)
        fitted_models[name] = model

        print(
            f"정확도: {result['accuracy']:.4f} | "
            f"Macro-F1: {result['macro_f1']:.4f} | "
            f"정상 오경보율: {result['normal_false_alarm_rate']:.4f} | "
            f"고위험 재현율: {result['high_alert_recall']:.4f}",
            flush=True
        )

    # Macro-F1 우선, 동률이면 고위험 재현율,
    # 그 다음 정상 오경보율을 고려
    results.sort(
        key=lambda r: (
            r["macro_f1"],
            r["high_alert_recall"],
            -r["normal_false_alarm_rate"],
        ),
        reverse=True,
    )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        out / "model_comparison_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_name = results[0]["model"]

    print(
        f"\n선택된 모델: {best_name}",
        flush=True
    )

    print(
        "\n[4/5] 선택 모델을 학습+검증 데이터로 재학습",
        flush=True
    )

    X_train_val = X[train | val]
    y_train_val = y[train | val]

    best_model = build_models()[best_name]

    best_model.fit(
        X_train_val,
        y_train_val
    )

    print(
        "\n[5/5] 최종 테스트 데이터 평가",
        flush=True
    )

    X_test = X[test]
    y_test = y[test]

    test_pred = best_model.predict(X_test)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            test_pred,
            labels=np.arange(5),
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_test,
        test_pred,
        labels=np.arange(5),
    )

    test_result = {
        "selected_model": best_name,
        "validation_comparison": results,
        "sample_counts": {
            "train": int(train.sum()),
            "validation": int(val.sum()),
            "test": int(test.sum()),
        },
        "test_accuracy": accuracy_score(
            y_test, test_pred
        ),
        "test_balanced_accuracy": balanced_accuracy_score(
            y_test, test_pred
        ),
        "test_macro_f1": f1.mean(),
        "test_normal_false_alarm_rate": np.mean(
            test_pred[y_test == 0] != 0
        ),
        "test_high_alert_recall": recall[4],
        "class_report": classification_report(
            y_test,
            test_pred,
            labels=np.arange(5),
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": cm.tolist(),
        "classes": CLASSES,
        "feature_count": int(X.shape[1]),
        "warning": (
            "Synthetic benchmark only. "
            "Not real-world gas detection accuracy "
            "or certified safety performance."
        ),
    }

    with open(
        out / "model_comparison_test.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            test_result,
            f,
            ensure_ascii=False,
            indent=2,
        )

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "classes": CLASSES,
            "feature_count": int(X.shape[1]),
            "window_points": 600,
        },
        out / "best_10m_window_classifier.joblib",
        compress=3,
    )

    report = [
        "# LabGuardian 10-minute model comparison",
        "",
        f"Selected model: **{best_name}**",
        "",
        "## Validation comparison",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Final test result",
        "",
        f"- Accuracy: {test_result['test_accuracy']:.4f}",
        f"- Balanced accuracy: {test_result['test_balanced_accuracy']:.4f}",
        f"- Macro-F1: {test_result['test_macro_f1']:.4f}",
        f"- Normal false-alarm rate: {test_result['test_normal_false_alarm_rate']:.4f}",
        f"- High-alert recall: {test_result['test_high_alert_recall']:.4f}",
        "",
        "## Confusion matrix",
        "",
        "Rows=true class; columns=predicted class.",
        "",
        str(cm),
        "",
        test_result["warning"],
    ]

    (out / "MODEL_BENCHMARK_REPORT.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n비교 완료!", flush=True)
    print(comparison.to_string(index=False), flush=True)
    print(
        f"\n최종 모델: {best_name}",
        flush=True
    )
    print(
        f"전체 소요 시간: {time.time() - start_all:.1f}초",
        flush=True
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="."
    )

    parser.add_argument(
        "--out",
        default="models"
    )

    args = parser.parse_args()

    main(
        Path(args.root),
        Path(args.out)
    )
