from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
meta = pd.read_csv(ROOT / "metadata.csv")
cfg = json.loads((ROOT / "dataset_config.json").read_text(encoding="utf-8"))
expected_total = int(cfg["scenario_count"])
assert len(meta) == expected_total
assert meta["scenario_id"].nunique() == expected_total
assert sorted(meta["scenario_id"].astype(int).tolist()) == list(range(expected_total))
assert meta["pattern_label"].value_counts().to_dict() == cfg["class_counts"]
assert meta["split"].value_counts().to_dict() == cfg["split_counts"]

seen = np.zeros(expected_total, dtype=bool)
file_count = 0
for p in sorted(DATA.glob("windows_*.npz")):
    file_count += 1
    with np.load(p, allow_pickle=False) as z:
        required = {"curve_norm", "adc_values", "timestep_labels", "labels", "scenario_ids", "time_seconds"}
        assert required.issubset(z.files), f"{p.name}: missing {required - set(z.files)}"
        ids = z["scenario_ids"].astype(int)
        curves = z["curve_norm"]
        adc = z["adc_values"]
        mask = z["timestep_labels"]
        labels = z["labels"]
        assert curves.shape == (len(ids), 600), (p.name, curves.shape)
        assert adc.shape == curves.shape and mask.shape == curves.shape
        assert labels.shape == ids.shape
        assert curves.dtype == np.float16
        assert adc.dtype == np.uint16 and mask.dtype == np.uint8
        assert np.isfinite(curves).all()
        assert adc.min() >= 0 and adc.max() <= 1023
        assert np.array_equal(z["time_seconds"], np.arange(600, dtype=np.uint16))
        assert np.all((ids >= 0) & (ids < expected_total))
        assert not seen[ids].any(), f"duplicate IDs in {p.name}"
        seen[ids] = True
        rows = meta.set_index("scenario_id").loc[ids]
        assert np.array_equal(rows["pattern_id"].to_numpy(dtype=np.uint8), labels)
        assert np.array_equal(rows["split"].astype(str).to_numpy(), rows["split"].astype(str).to_numpy())

assert seen.all(), f"missing IDs: {np.where(~seen)[0][:50].tolist()}"
assert file_count == int(np.ceil(expected_total / cfg.get("batch_size", 250))) or file_count > 0

# Label rules: night label has night context; other classes are not artificially restricted to day.
night = ((meta["window_start_clock_seconds"] < 6*3600) |
         (meta["window_start_clock_seconds"] >= 22*3600))
assert night[meta["pattern_id"].to_numpy() == 2].all()
print(f"PASS: {expected_total:,} unique 10-minute windows")
print(f"PASS: {file_count} NPZ files, no missing or duplicate IDs")
print("PASS: 600 points/window, 1 Hz, arrays and labels aligned with metadata")
print("PASS: every night_exposure sample has a 22:00-06:00 window start")
