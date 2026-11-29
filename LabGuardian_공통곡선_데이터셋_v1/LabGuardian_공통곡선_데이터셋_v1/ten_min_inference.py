"""10-minute model adapter used by the existing LabGuardian Streamlit app.

The Streamlit app owns the only Arduino serial connection. This module only
receives parsed ADC values and classifies independent, non-overlapping
600-sample windows for each sensor.
"""
from __future__ import annotations

import importlib.util
import io
import json
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np


APP_DIR = Path(__file__).resolve().parent
TEN_MIN_DIR = APP_DIR.parent / "model_10min"
SCRIPTS_DIR = TEN_MIN_DIR / "scripts"
MODEL_PATH = TEN_MIN_DIR / "models" / "best_10m_window_classifier.joblib"
CONFIG_PATH = TEN_MIN_DIR / "config" / "sensor_risk_thresholds_10min.json"
WINDOW_SIZE = 600
SENSORS = ("mq3", "mq9", "mq135")


def _load_module(module_name: str, file_path: Path):
    if not file_path.is_file():
        raise FileNotFoundError(f"필요한 10분 모델 파일이 없습니다: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"모듈을 불러올 수 없습니다: {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 24시간 모델의 train_models.py와 모듈 이름이 충돌하지 않도록
# 10분 모델 전용 학습 코드와 게이트 코드를 경로로 독립 로딩합니다.
_train_module = _load_module(
    "labguardian_10m_train_models",
    SCRIPTS_DIR / "train_models.py",
)
_gate_module = _load_module(
    "labguardian_10m_sensor_risk_gate",
    SCRIPTS_DIR / "sensor_risk_gate.py",
)
make_features = _train_module.make_features
classify_window = _gate_module.classify_window


class TenMinuteLiveAnalyzer:
    """Collect and classify independent 600-point windows per sensor."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        config_path: Path = CONFIG_PATH,
    ):
        model_path = Path(model_path)
        config_path = Path(config_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"10분 모델 파일이 없습니다: {model_path}")
        if not config_path.is_file():
            raise FileNotFoundError(f"10분 기준 설정 파일이 없습니다: {config_path}")

        bundle = joblib.load(model_path)
        required = {"model", "classes", "feature_count"}
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"모델 번들에 필수 항목이 없습니다: {sorted(missing)}")

        self.model = bundle["model"]
        self.classes = list(bundle["classes"])
        self.expected_features = int(bundle["feature_count"])
        self.window_points = int(bundle.get("window_points", WINDOW_SIZE))
        self.model_name = bundle.get("model_name", type(self.model).__name__)

        if self.window_points != WINDOW_SIZE:
            raise ValueError(
                f"10분 모델 입력 길이가 600이 아닙니다: {self.window_points}"
            )

        model_feature_count = getattr(
            self.model, "n_features_in_", self.expected_features
        )
        if int(model_feature_count) != self.expected_features:
            raise ValueError(
                "저장된 모델의 feature 수와 번들의 feature_count가 일치하지 않습니다."
            )

        with config_path.open("r", encoding="utf-8") as file:
            self.config = json.load(file)

        self.buffers: dict[str, list[float]] = {
            sensor: [] for sensor in SENSORS
        }
        self.window_starts: dict[str, datetime | None] = {
            sensor: None for sensor in SENSORS
        }

        self.warning = (
            "합성 데이터로 학습된 프로토타입 모델입니다. ADC 기준은 실측 ppm 보정값이 아니며, "
            "실제 가스 노출 또는 실험실 안전 여부를 검증하지 않습니다."
        )

    def reset(self) -> None:
        """Reset every sensor's partial window after a serial reconnect."""
        for sensor in SENSORS:
            self.reset_sensor(sensor)

    def reset_sensor(self, sensor: str) -> None:
        if sensor not in self.buffers:
            raise ValueError(f"지원하지 않는 센서: {sensor}")
        self.buffers[sensor].clear()
        self.window_starts[sensor] = None

    def buffer_length(self, sensor: str) -> int:
        if sensor not in self.buffers:
            raise ValueError(f"지원하지 않는 센서: {sensor}")
        return len(self.buffers[sensor])

    @staticmethod
    def _make_features(curve_norm: np.ndarray, start_hour: int) -> np.ndarray:
        curves = np.asarray(
            curve_norm, dtype=np.float32
        ).reshape(1, WINDOW_SIZE)
        clock_seconds = np.asarray(
            [start_hour * 3600], dtype=np.float32
        )

        # train_models.make_features()의 안내 print가 Streamlit 로그를
        # 매 분류마다 어지럽히지 않도록 출력만 억제합니다.
        with redirect_stdout(io.StringIO()):
            features = make_features(curves, clock_seconds)

        return np.asarray(features, dtype=np.float32)

    def _predict_from_features(self, features: np.ndarray) -> str:
        if features.shape[1] != self.expected_features:
            raise ValueError(
                f"10분 모델 특징 수 불일치: "
                f"{features.shape[1]} != {self.expected_features}"
            )

        predicted_index = int(self.model.predict(features)[0])
        if not 0 <= predicted_index < len(self.classes):
            raise ValueError(f"모델이 알 수 없는 class index를 반환했습니다: {predicted_index}")
        return self.classes[predicted_index]

    def _probabilities(self, features: np.ndarray) -> dict[str, float]:
        if not hasattr(self.model, "predict_proba"):
            return {}

        probabilities = self.model.predict_proba(features)[0]
        model_classes = getattr(self.model, "classes_", range(len(probabilities)))

        result = {}
        for class_index, probability in zip(model_classes, probabilities):
            label_index = int(class_index)
            if 0 <= label_index < len(self.classes):
                result[self.classes[label_index]] = float(probability)
        return result

    def update(
        self,
        sensor: str,
        adc_value: float,
        sample_time: datetime | None = None,
    ) -> dict | None:
        """Add one reading; return a result after exactly 600 samples."""
        if sensor not in self.buffers:
            raise ValueError(f"지원하지 않는 센서: {sensor}")

        value = float(adc_value)
        if not np.isfinite(value) or not 0 <= value <= 1023:
            raise ValueError("ADC 값은 0~1023 범위의 유한한 숫자여야 합니다.")

        now = sample_time or datetime.now().astimezone()
        buffer = self.buffers[sensor]

        if not buffer:
            self.window_starts[sensor] = now
        buffer.append(value)

        if len(buffer) < WINDOW_SIZE:
            return None

        # 600개가 모였으므로 현재 구간은 처리 후 성공/실패와 관계없이
        # 반드시 비워 다음 데이터가 잘못된 601개 구간에 붙지 않게 합니다.
        values = np.asarray(buffer, dtype=np.float32)
        window_start = self.window_starts[sensor] or now
        start_hour = int(window_start.hour)
        feature_holder: dict[str, np.ndarray] = {}

        def predict_label(curve: np.ndarray, hour: int) -> str:
            features = self._make_features(curve, hour)
            feature_holder["features"] = features
            return self._predict_from_features(features)

        try:
            gate_result = classify_window(
                adc_values=values,
                sensor=sensor,
                start_hour=start_hour,
                predict_label=predict_label,
                config=self.config,
            )

            features = feature_holder.get("features")
            probabilities = (
                self._probabilities(features)
                if gate_result["model_used"] and features is not None
                else {}
            )

            return {
                **gate_result,
                "sensor": sensor,
                "probabilities": probabilities,
                "input_points": int(len(values)),
                "window_start": window_start.astimezone().isoformat(
                    timespec="seconds"
                ),
                "window_end": now.astimezone().isoformat(
                    timespec="seconds"
                ),
                "model_name": self.model_name,
                "warning": self.warning,
            }
        finally:
            self.reset_sensor(sensor)
