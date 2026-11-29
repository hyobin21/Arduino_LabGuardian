
from pathlib import Path
import argparse, time, joblib
import numpy as np
import pandas as pd
from train_models import make_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_10m_window_classifier.joblib"

def predict_curve(curve_norm, sensor, clock_seconds, bundle=None):
    curve = np.asarray(curve_norm, dtype=np.float32).reshape(1, -1)
    if curve.shape != (1, 600) or not np.isfinite(curve).all():
        raise ValueError("curve_norm must contain exactly 600 finite values.")
    if sensor not in ("mq3", "mq9", "mq135"):
        raise ValueError("sensor must be mq3, mq9 or mq135.")
    bundle = bundle if bundle is not None else joblib.load(MODEL_PATH)
    X = make_features(curve, np.asarray([sensor]), np.asarray([clock_seconds]))
    model = bundle["model"]
    label_id = int(model.predict(X)[0])
    result = {"label": bundle["classes"][label_id], "probabilities": {}}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        result["probabilities"] = {bundle["classes"][i]: float(v) for i, v in enumerate(p)}
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="600 rows, columns curve_norm,sensor, optional clock_seconds")
    p.add_argument("--sensor", choices=["mq3","mq9","mq135"], default=None)
    p.add_argument("--clock-seconds", type=int, default=None)
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    if "curve_norm" not in df or len(df) != 600:
        raise ValueError("CSV must contain exactly 600 rows and a curve_norm column.")
    sensor = a.sensor or (str(df["sensor"].iloc[0]) if "sensor" in df else None)
    if sensor is None:
        raise ValueError("Pass --sensor or include a sensor column.")
    clock = a.clock_seconds
    if clock is None:
        if "clock_seconds" in df:
            clock = int(df["clock_seconds"].iloc[0])
        else:
            now = time.localtime()
            clock = now.tm_hour*3600 + now.tm_min*60 + now.tm_sec
    result = predict_curve(df["curve_norm"].to_numpy(), sensor, clock)
    print("Prediction:", result["label"])
    for k,v in result["probabilities"].items():
        print(f"{k}: {v:.4f}")
    print("Warning: synthetic-trained classifier; not a certified gas safety determination.")

if __name__ == "__main__":
    main()

