from pathlib import Path
import json

import numpy as np


LABELS = {
    0: "normal",
    1: "long_exposure",
    2: "night_exposure",
    3: "repeated_exposure",
    4: "high_alert_pattern",
}


def load_threshold_config():
    """센서별 위험 기준 JSON 설정을 불러옵니다."""
    path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "sensor_risk_thresholds_10min.json"
    )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_sensor_thresholds(sensor, config):
    """센서별 baseline, 노출 진입값, IDLH 기준을 계산합니다."""
    if sensor not in config["sensors"]:
        raise ValueError(f"지원하지 않는 센서입니다: {sensor}")

    spec = config["sensors"][sensor]

    baseline = float(
        config["baseline_adc_provisional"][sensor]
    )
    twa = float(spec["twa_adc_reference"])
    fraction = float(config["twa_fraction"])

    calculated_entry = baseline + fraction * (twa - baseline)

    override = spec["exposure_entry_adc_override"]

    exposure_entry = (
        float(override)
        if override is not None
        else calculated_entry
    )

    return {
        "baseline": baseline,
        "twa": twa,
        "exposure_entry": exposure_entry,
        "idlh": float(spec["idlh_adc_reference"]),
        "stel": spec["stel_adc_reference"],
    }


def normalize_adc_window(adc_values, sensor, config):
    """600개 ADC 값을 모델 입력용 곡선으로 정규화합니다."""
    values = np.asarray(adc_values, dtype=np.float32)

    if values.shape != (600,):
        raise ValueError("10분 분류에는 600개의 ADC 샘플이 필요합니다.")

    thresholds = get_sensor_thresholds(sensor, config)

    baseline = thresholds["baseline"]
    twa = thresholds["twa"]

    excursion = max(twa - baseline, 1.0)

    normalized = (values - baseline) / excursion

    return normalized.astype(np.float32)


def is_night(start_hour, config):
    """측정 시작 시간이 야간 시간대인지 확인합니다."""
    start = config["night_window"]["start_hour"]
    end = config["night_window"]["end_hour"]

    return start_hour >= start or start_hour < end


def classify_window(
    adc_values,
    sensor,
    start_hour,
    predict_label,
    config,
):
    """
    ADC 위험 기준을 먼저 확인한 뒤,
    기준을 통과한 경우에만 기존 AI 모델로 분류합니다.
    """

    values = np.asarray(adc_values, dtype=np.float32)

    if values.shape != (600,):
        raise ValueError("10분 분류에는 600개의 ADC 샘플이 필요합니다.")

    if not 0 <= start_hour <= 23:
        raise ValueError("start_hour는 0~23 사이의 정수여야 합니다.")

    thresholds = get_sensor_thresholds(sensor, config)

    peak = float(np.max(values))
    night = is_night(start_hour, config)

    # 1. IDLH 기준 초과 시 즉시 위험 경보
    if peak >= thresholds["idlh"]:
        return {
            "predicted_label": "high_alert_pattern",
            "reason": "IDLH_ADC_TRIGGER",
            "model_used": False,
        }

    # 2. 노출 진입 기준 미만이면 정상
    if peak < thresholds["exposure_entry"]:
        return {
            "predicted_label": "normal",
            "reason": "BELOW_EXPOSURE_THRESHOLD",
            "model_used": False,
        }

    # 3. 노출 진입 기준을 통과한 경우 AI 모델 실행
    curve_norm = normalize_adc_window(
        values,
        sensor,
        config,
    )

    prediction = predict_label(curve_norm, start_hour)

    if isinstance(prediction, (int, np.integer)):
        prediction = LABELS[int(prediction)]

    # 4. 야간이 아닌데 야간 노출로 분류되면 장시간 노출로 변경
    if prediction == "night_exposure" and not night:
        prediction = "long_exposure"

    # 5. IDLH는 위에서 ADC 기준으로 판정했으므로
    # 모델의 high_alert_pattern 예측만으로 경보하지 않음
    if prediction == "high_alert_pattern":
        prediction = "long_exposure"

    return {
        "predicted_label": prediction,
        "reason": "ADC_GATE_PASSED",
        "model_used": True,
    }