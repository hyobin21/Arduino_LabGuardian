"""Optional simulation mapping from common normalized curve to sensor ADC scale."""
import json
from pathlib import Path
import numpy as np

CONFIG_PATH = Path(__file__).with_name("sensor_risk_thresholds.json")

def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def map_curve_to_adc(curve_norm, sensor: str, baseline_adc: float = 195.0,
                     config_path=CONFIG_PATH):
    """Map curve_norm=0 to baseline; curve_norm=1 to that sensor's TWA ADC.

    This is a synthetic scaling convenience, not a physical gas calibration.
    """
    cfg = load_config(config_path)
    key = sensor.lower().replace("-", "")
    if key not in cfg["sensors"]:
        raise ValueError(f"Unknown sensor: {sensor}. Use mq3, mq9, or mq135.")
    twa_adc = cfg["sensors"][key]["twa_8h"]["adc"]
    x = np.asarray(curve_norm, dtype=np.float32)
    adc = baseline_adc + x * (float(twa_adc) - baseline_adc)
    return np.clip(np.rint(adc), 0, 1023).astype(np.uint16)

if __name__ == "__main__":
    demo = np.array([-0.02, 0.0, 0.7, 1.0, 1.1], dtype=np.float32)
    for name in ("mq3", "mq9", "mq135"):
        print(name, map_curve_to_adc(demo, name).tolist())
