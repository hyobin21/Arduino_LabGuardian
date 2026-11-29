# LabGuardian 10-minute independent dataset v3

## Design principle
This is a newly generated 10-minute dataset. It does **not** cut existing 24-hour sequences into 144 consecutive windows and it does **not** divide every 24-hour event duration by 144.

It uses the 24-hour v1 generator as a pattern reference:
- baseline offset, slow drift, correlated noise and white noise;
- asymmetric event rise, uneven plateau, dips, incomplete recovery and local roughness;
- original five pattern labels and sensor-independent normalized-curve concept.

The duration, onset and event-count distributions are then deliberately redesigned for a 600-second window. This avoids compressing hour-scale events into a few seconds.

## Dataset
- 25,000 independent 10-minute windows (5,000 per class)
- 600 points/window, sampled at 1 Hz
- `curve_norm`: common normalized curve
- `adc_values`: illustrative ADC mapping for one randomly assigned MQ sensor per scenario
- `timestep_labels`: per-second event annotation
- `metadata.csv`: sensor, baseline, start clock, event spans, split, and generator parameters
- 20,000 train / 2,500 validation / 2,500 test

## Class interpretation
- `normal`: variable baseline/noise, benign excursions and occasional moderate transient
- `long_exposure`: one broad sustained rise/plateau/recovery inside the 10-minute window
- `night_exposure`: one or two short-to-medium exposure events; window begins between 22:00 and 06:00
- `repeated_exposure`: two to five irregularly spaced rises, varied amplitudes and incomplete recoveries
- `high_alert_pattern`: one or two rapid, prominent high-amplitude events; not an IDLH result

For mutually exclusive single-label classification, a broad sustained long-exposure morphology is assigned to `long_exposure` even if it occurs at night. Night exposure is the shorter-to-medium event class constrained to nighttime. This semantic priority is explicit in the synthetic labels.

## App boundary
The model predicts one dominant label for each 10-minute window. Consecutive prediction merging is intentionally not included; it belongs in the app layer.

## Reproducibility (PowerShell)
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts\verify_dataset.py
```

Regenerate all data:
```powershell
python scripts\generate_10min_dataset.py --out . --per-class 5000 --seed 20261129 --batch-size 250
python scripts\verify_dataset.py
python scripts\train_models.py --root . --out models
```

## Model file compatibility
The included joblib model was trained with the package versions listed in `ENVIRONMENT.txt`. Scikit-learn joblib files are version-sensitive. For the most reliable app integration, use the pinned environment or run `scripts\\train_models.py` inside the Python environment used by the app.

## Important scientific limitations
All data are synthetic. `curve_norm` is a dimensionless simulation scale and `adc_values` are an illustrative mapping, not ppm or a calibrated MQ sensor response. The dataset currently represents one MQ sensor per window, not three simultaneous channels. Cross-sensitivity, temperature/humidity, sensor warm-up/aging, hardware drift and actual measured exposure traces are not modeled. Use measured sensor data to validate and recalibrate before any real safety use.
