"""Integrity checks for LabGuardian common-curve data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

EXPECTED = {"normal": 200, "long_exposure": 200, "night_exposure": 200,
            "repeated_exposure": 200, "high_alert_pattern": 200}

def main(root: Path):
    meta = pd.read_csv(root / "metadata.csv")
    assert len(meta) == 1000, f"Expected 1000 scenarios, got {len(meta)}"
    assert meta.scenario_id.nunique() == 1000
    assert meta.pattern_label.value_counts().to_dict() == EXPECTED
    assert meta.split.value_counts().to_dict() == {"train": 800, "validation": 100, "test": 100}
    seen = 0
    for file in sorted((root / "data").glob("*.npz")):
        with np.load(file, allow_pickle=False) as z:
            curves = z["curve_norm"]
            labels = z["labels"]
            ids = z["scenario_ids"]
            times = z["time_seconds"]
            assert curves.ndim == 2 and curves.shape[1] == 86400, (file, curves.shape)
            assert curves.dtype == np.float16
            assert np.isfinite(curves).all(), f"Non-finite values in {file}"
            assert labels.shape[0] == curves.shape[0] == ids.shape[0]
            assert len(times) == 86400 and times[0] == 0 and times[-1] == 86399
            seen += len(ids)
    assert seen == 1000, f"Expected 1000 curve records, got {seen}"
    print("PASS: 1,000 scenarios; 200 per class; 800/100/100 split; 86,400 points per scenario.")
    print("PASS: all stored curve values are finite and stored in float16.")
    print("NOTE: these are synthetic normalized curves, not calibrated gas measurements.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset_dir", nargs="?", default="LabGuardian_dataset_v1")
    a = p.parse_args()
    main(Path(a.dataset_dir))
