"""
LabGuardian live inference module.

The trained model was fitted on ONE normalized 24-hour curve per scenario.
Therefore, this module predicts one sensor's rolling 24-hour pattern at a time.
It does not claim to infer gas concentration (ppm) or validated safety levels.
"""

from collections import deque
from pathlib import Path
import json

import joblib
import numpy as np

from train_models import extract_features, LABELS


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model_output" / "best_synthetic_pattern_model.joblib"
DEFAULT_CONFIG_PATH = BASE_DIR / "sensor_risk_thresholds.json"

BASELINE_ADC = 195.0
WINDOW_SECONDS = 24 * 60 * 60

SENSOR_KEYS = {
    "mq3": "mq3",
    "mq-3": "mq3",
    "mq9": "mq9",
    "mq-9": "mq9",
    "mq135": "mq135",
    "mq-135": "mq135",
}


def load_sensor_config(config_path=DEFAULT_CONFIG_PATH):
    """Load the user-provided ADC reference configuration."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_sensor_name(sensor):
    key = str(sensor).lower().replace("_", "").replace(" ", "")
    if key not in SENSOR_KEYS:
        raise ValueError("sensor must be MQ-3, MQ-9, or MQ-135")
    return SENSOR_KEYS[key]


def adc_to_normalized(adc_values, sensor, config=None,
                      baseline_adc=BASELINE_ADC):
    """
    Convert ADC readings to the same common normalized scale used by
    the synthetic dataset:
      0.0 = baseline ADC
      1.0 = configured TWA-reference ADC

    IMPORTANT: This is only a provisional scale mapping. It is NOT a
    calibrated ADC-to-ppm conversion.
    """
    sensor_key = normalize_sensor_name(sensor)
    if config is None:
        config = load_sensor_config()

    try:
        twa_adc = float(config["sensors"][sensor_key]["twa_8h"]["adc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing valid TWA ADC reference for {sensor_key}") from exc

    if twa_adc == baseline_adc:
        raise ValueError("TWA ADC reference must differ from baseline ADC")

    adc = np.asarray(adc_values, dtype=np.float32)
    if adc.ndim != 1:
        raise ValueError("adc_values must be a one-dimensional sequence")
    if not np.all(np.isfinite(adc)):
        raise ValueError("adc_values contains NaN or infinite values")
    if np.any((adc < 0) | (adc > 1023)):
        raise ValueError("ADC readings must be between 0 and 1023")

    return (adc - float(baseline_adc)) / (twa_adc - float(baseline_adc))


def load_trained_model(model_path=DEFAULT_MODEL_PATH):
    """Load the already-trained ExtraTrees model."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Run train_models.py first and check model_output."
        )
    return joblib.load(path)


def predict_24h_adc(adc_values, sensor, model=None,
                    model_path=DEFAULT_MODEL_PATH,
                    config_path=DEFAULT_CONFIG_PATH):
    """
    Classify exactly one 24-hour (86,400 point) ADC sequence for one sensor.
    Returns predicted label and class probabilities.
    """
    adc = np.asarray(adc_values, dtype=np.float32)
    if adc.ndim != 1 or len(adc) != WINDOW_SECONDS:
        raise ValueError(
            f"Expected exactly {WINDOW_SECONDS:,} readings (24 hours at 1 Hz); "
            f"received {len(adc) if adc.ndim == 1 else 'a non-1D array'}."
        )

    config = load_sensor_config(config_path)
    curve_norm = adc_to_normalized(adc, sensor, config=config)

    # Match the exact feature extraction used during model training.
    features = extract_features(curve_norm.astype(np.float32)).reshape(1, -1)

    if features.shape[1] != 103:
        raise RuntimeError(
            f"Expected 103 model features, got {features.shape[1]}."
        )

    if model is None:
        model = load_trained_model(model_path)

    predicted_index = int(model.predict(features)[0])
    predicted_label = LABELS[predicted_index]

    probabilities = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        for class_index, probability in zip(model.classes_, probs):
            probabilities[LABELS[int(class_index)]] = float(probability)

    return {
        "sensor": normalize_sensor_name(sensor),
        "predicted_label": predicted_label,
        "probabilities": probabilities,
        "window_seconds": WINDOW_SECONDS,
        "input_points": int(len(adc)),
        "warning": (
            "Prediction is based on synthetic normalized training data. "
            "It is not a validated gas concentration or safety determination."
        ),
    }


class LiveAnalyzer:
    """
    Maintains one rolling 24-hour buffer per sensor.
    A prediction becomes available only after 86,400 readings for that
    sensor have been collected. Thereafter, it predicts every
    predict_every_seconds new readings.
    """

    def __init__(self, model=None, model_path=DEFAULT_MODEL_PATH,
                 config_path=DEFAULT_CONFIG_PATH,
                 predict_every_seconds=60):
        if predict_every_seconds < 1:
            raise ValueError("predict_every_seconds must be >= 1")

        self.model = model if model is not None else load_trained_model(model_path)
        self.config = load_sensor_config(config_path)
        self.predict_every_seconds = int(predict_every_seconds)
        self.buffers = {
            "mq3": deque(maxlen=WINDOW_SECONDS),
            "mq9": deque(maxlen=WINDOW_SECONDS),
            "mq135": deque(maxlen=WINDOW_SECONDS),
        }
        self.samples_since_prediction = {key: 0 for key in self.buffers}

    def update(self, sensor, adc_value):
        """Add one ADC reading. Return None until a full window is ready."""
        sensor_key = normalize_sensor_name(sensor)
        value = float(adc_value)

        if not np.isfinite(value) or not 0 <= value <= 1023:
            raise ValueError("adc_value must be a finite number from 0 to 1023")

        buffer = self.buffers[sensor_key]
        buffer.append(value)
        self.samples_since_prediction[sensor_key] += 1

        if len(buffer) < WINDOW_SECONDS:
            return None

        if self.samples_since_prediction[sensor_key] < self.predict_every_seconds:
            return None

        self.samples_since_prediction[sensor_key] = 0
        return predict_24h_adc(
            np.fromiter(buffer, dtype=np.float32, count=WINDOW_SECONDS),
            sensor_key,
            model=self.model,
            config_path=DEFAULT_CONFIG_PATH,
        )


if __name__ == "__main__":
    model = load_trained_model()
    print("LabGuardian model loaded successfully.")
    print("Model type:", type(model).__name__)
    print("Expected feature count:", getattr(model, "n_features_in_", "unknown"))
    print("Classes:", LABELS)
    print(
        "Live prediction requires a complete 24-hour window "
        f"({WINDOW_SECONDS:,} readings per sensor at 1 Hz)."
    )
