from pathlib import Path
import sys

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_models import make_features
from scripts.sensor_risk_gate import (
    load_threshold_config,
    classify_window,
)


# 기존 학습 모델 불러오기
MODEL_PATH = ROOT / "models" / "best_10m_window_classifier.joblib"

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
classes = bundle["classes"]
expected_features = bundle["feature_count"]

config = load_threshold_config()


# 기존 학습 코드와 동일한 특징 추출 방식 사용
def predict_label(curve_norm, start_hour):

    curves = np.asarray(
        curve_norm,
        dtype=np.float32
    ).reshape(1, 600)

    clock_seconds = np.array(
        [start_hour * 3600],
        dtype=np.float32
    )

    features = make_features(
        curves,
        clock_seconds
    )

    if features.shape[1] != expected_features:
        raise ValueError(
            f"특징 수 불일치: "
            f"{features.shape[1]} != {expected_features}"
        )

    prediction = int(model.predict(features)[0])

    return classes[prediction]


def test_sensor(sensor, adc_value, hour):

    adc_window = np.full(
        600,
        adc_value,
        dtype=np.float32
    )

    result = classify_window(
        adc_values=adc_window,
        sensor=sensor,
        start_hour=hour,
        predict_label=predict_label,
        config=config,
    )

    print(f"\n센서: {sensor}")
    print(f"입력 ADC: {adc_value}")
    print(f"측정 시작 시간: {hour}시")
    print(f"분류 결과: {result['predicted_label']}")
    print(f"판별 사유: {result['reason']}")
    print(f"AI 모델 사용: {result['model_used']}")


if __name__ == "__main__":

    print("LabGuardian 모델 연결 테스트")
    print("모델:", bundle["model_name"])
    print("특징 수:", expected_features)

    # 정상 범위 테스트
    test_sensor("mq3", 235, 14)
    test_sensor("mq9", 235, 14)
    test_sensor("mq135", 235, 14)

    # 노출 진입 기준 통과 테스트
    test_sensor("mq3", 750, 14)
    test_sensor("mq9", 600, 14)
    test_sensor("mq135", 450, 14)

    print("\n모델 연결 테스트 종료")