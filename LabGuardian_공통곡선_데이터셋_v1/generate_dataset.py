"""Generate LabGuardian's sensor-independent 24-hour synthetic curve dataset.

The target is pattern-shape classification, not direct gas-concentration estimation.
curve_norm == 0 represents the nominal ADC baseline (195).
curve_norm == 1 represents the user-supplied TWA ADC excursion for a sensor after
sensor-specific scaling. Values may be negative (below baseline) or above 1.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = {
    0: "normal",
    1: "long_exposure",
    2: "night_exposure",
    3: "repeated_exposure",
    4: "high_alert_pattern",
}
SECONDS_PER_DAY = 86_400
BASELINE_ADC = 195
TWA_ADC_REFERENCE = {"mq3": 995, "mq9": 719, "mq135": 323}


def smooth_noise(rng: np.random.Generator, n: int, scale: float,
                 knot_seconds: int = 600) -> np.ndarray:
    """Correlated, slowly varying noise, interpolated from random knots."""
    knot_n = max(3, int(np.ceil(n / knot_seconds)) + 1)
    xp = np.linspace(0, n - 1, knot_n)
    yp = rng.normal(0.0, scale, knot_n)
    return np.interp(np.arange(n), xp, yp).astype(np.float32)


def make_background(rng: np.random.Generator, n: int) -> np.ndarray:
    """Baseline offset + slow drift + colored and white noise."""
    offset = rng.uniform(-0.045, 0.035)
    slow = smooth_noise(rng, n, rng.uniform(0.003, 0.018),
                        int(rng.integers(900, 3600)))
    colored = smooth_noise(rng, n, rng.uniform(0.002, 0.012),
                           int(rng.integers(90, 900)))
    white = rng.normal(0.0, rng.uniform(0.0008, 0.004), n).astype(np.float32)
    return (offset + slow + colored + white).astype(np.float32)


def add_event(curve: np.ndarray, rng: np.random.Generator, start: int,
              rise_s: int, hold_s: int, fall_s: int, amplitude: float,
              incomplete_recovery: float = 0.0) -> None:
    """Add one varied, asymmetric event with a non-flat, perturbed upper phase."""
    n = len(curve)
    start = int(np.clip(start, 0, n - 1))
    rise_s, hold_s, fall_s = max(1, int(rise_s)), max(0, int(hold_s)), max(1, int(fall_s))
    end = min(n, start + rise_s + hold_s + fall_s)
    if end <= start:
        return
    total = end - start
    r_end = min(rise_s, total)
    h_end = min(rise_s + hold_s, total)
    x = np.zeros(total, dtype=np.float32)

    # Randomized curve geometry: convex/concave rises and recoveries.
    p_r = rng.uniform(0.55, 2.3)
    p_f = rng.uniform(0.55, 2.4)
    if r_end > 0:
        u = np.linspace(0.0, 1.0, r_end, endpoint=False, dtype=np.float32)
        x[:r_end] = np.power(u, p_r)
    if h_end > r_end:
        m = h_end - r_end
        hold = np.ones(m, dtype=np.float32)
        # Uneven plateau: slow wandering, oscillation, dips, and partial recovery.
        hold += smooth_noise(rng, m, rng.uniform(0.008, 0.085),
                             int(rng.integers(90, 1800)))
        if rng.random() < 0.75 and m > 30:
            phase = rng.uniform(0, 2*np.pi)
            period = rng.uniform(90, max(120, min(7200, m*2)))
            hold += rng.uniform(0.005, 0.055) * np.sin(
                np.arange(m, dtype=np.float32) * (2*np.pi/period) + phase)
        # Optional partial dips; not all peaks become a flat plateau.
        for _ in range(int(rng.integers(0, 4))):
            if m < 20:
                break
            center = rng.uniform(0, m)
            width = rng.uniform(max(5, m*0.015), max(6, m*0.18))
            depth = rng.uniform(0.04, 0.35)
            idx = np.arange(m, dtype=np.float32)
            hold -= depth * np.exp(-0.5*((idx-center)/width)**2)
        x[r_end:h_end] = np.clip(hold, 0.45, 1.25)
    if total > h_end:
        m = total - h_end
        v = np.linspace(0.0, 1.0, m, endpoint=True, dtype=np.float32)
        recovery = np.power(np.maximum(0.0, 1.0-v), p_f)
        if incomplete_recovery > 0:
            recovery = incomplete_recovery + (1-incomplete_recovery)*recovery
        x[h_end:] = recovery
    # Event-specific roughness prevents identical, idealized curves.
    local_rough = smooth_noise(rng, total, rng.uniform(0.002, 0.035),
                               int(rng.integers(30, 600)))
    x = np.clip(x + local_rough, 0.0, 1.3)
    curve[start:end] += (amplitude * x).astype(np.float32)


def make_scenario(label: int, rng: np.random.Generator,
                  n: int = SECONDS_PER_DAY) -> tuple[np.ndarray, dict]:
    curve = make_background(rng, n)
    params: dict = {"label": LABELS[label]}

    if label == 0:  # Normal: can sit below baseline and have brief mild excursions.
        count = int(rng.integers(0, 6))
        events = []
        for _ in range(count):
            start = int(rng.integers(0, n-1))
            rise = int(rng.integers(3, 180))
            hold = int(rng.integers(0, 240))
            fall = int(rng.integers(8, 360))
            amp = float(rng.uniform(0.025, 0.32))
            add_event(curve, rng, start, rise, hold, fall, amp,
                      incomplete_recovery=float(rng.uniform(0, 0.08)))
            events.append({"start_s": start, "rise_s": rise, "hold_s": hold,
                           "fall_s": fall, "amplitude": round(amp, 4)})
        # Some normal scenarios include a slow, low-amplitude baseline wander.
        if rng.random() < 0.4:
            start = int(rng.integers(0, n-7200))
            add_event(curve, rng, start, int(rng.integers(600, 1800)),
                      int(rng.integers(1800, 7200)), int(rng.integers(600, 2400)),
                      float(rng.uniform(0.025, 0.075)),
                      incomplete_recovery=float(rng.uniform(0, 0.12)))
        params["brief_excursions"] = events

    elif label == 1:  # Long exposure: sustained elevated period, varied internal shape.
        start = int(rng.integers(0, n-8*3600))
        rise = int(rng.integers(5*60, 90*60))
        hold = int(rng.integers(90*60, 7*3600))
        fall = int(rng.integers(5*60, 90*60))
        amp = float(rng.uniform(0.28, 0.92))  # includes sustained ~70% reference excursions
        add_event(curve, rng, start, rise, hold, fall, amp,
                  incomplete_recovery=float(rng.uniform(0, 0.22)))
        # Long exposures may contain partial dips or secondary increases.
        secondary = []
        if rng.random() < 0.65:
            s2 = int(start + rise + rng.uniform(0.15, 0.8)*hold)
            if s2 < n-1800:
                a2 = float(rng.uniform(0.04, 0.22))
                add_event(curve, rng, s2, int(rng.integers(60, 1200)),
                          int(rng.integers(300, 2400)), int(rng.integers(300, 1800)),
                          a2, incomplete_recovery=float(rng.uniform(0.1, 0.5)))
                secondary.append({"start_s": s2, "amplitude": round(a2, 4)})
        params.update({"start_s": start, "rise_s": rise, "hold_s": hold,
                       "fall_s": fall, "amplitude": round(amp, 4),
                       "secondary_events": secondary})

    elif label == 2:  # Night exposure: event(s) confined to 22:00-06:00.
        night_windows = [(0, 6*3600), (22*3600, 24*3600)]
        count = int(rng.integers(1, 4))
        events = []
        for _ in range(count):
            lo, hi = night_windows[int(rng.integers(0, 2))]
            rise = int(rng.integers(30, 15*60))
            hold = int(rng.integers(3*60, 55*60))
            fall = int(rng.integers(60, 20*60))
            width = rise + hold + fall
            if width >= hi-lo:
                hold = max(60, hi-lo-rise-fall-1)
                width = rise+hold+fall
            start = int(rng.integers(lo, max(lo+1, hi-width+1)))
            amp = float(rng.uniform(0.12, 0.78))
            add_event(curve, rng, start, rise, hold, fall, amp,
                      incomplete_recovery=float(rng.uniform(0, 0.18)))
            events.append({"start_s": start, "rise_s": rise, "hold_s": hold,
                           "fall_s": fall, "amplitude": round(amp, 4)})
        # Low-level daytime fluctuations prevent a simplistic day=flat rule.
        if rng.random() < 0.7:
            start = int(rng.integers(7*3600, 20*3600))
            add_event(curve, rng, start, int(rng.integers(10, 120)),
                      int(rng.integers(0, 180)), int(rng.integers(20, 300)),
                      float(rng.uniform(0.015, 0.08)))
        params["night_events"] = events

    elif label == 3:  # Repeated: irregular events, varied widths and incomplete recoveries.
        count = int(rng.integers(3, 9))
        starts = np.sort(rng.choice(np.arange(0, n-3600, 60), size=count, replace=False))
        events = []
        for start in starts:
            rise = int(rng.integers(10, 18*60))
            hold = int(rng.integers(0, 45*60))
            fall = int(rng.integers(20, 35*60))
            amp = float(rng.uniform(0.10, 0.72))
            add_event(curve, rng, int(start), rise, hold, fall, amp,
                      incomplete_recovery=float(rng.uniform(0, 0.35)))
            events.append({"start_s": int(start), "rise_s": rise, "hold_s": hold,
                           "fall_s": fall, "amplitude": round(amp, 4)})
        params["repeated_events"] = events

    else:  # High-alert pattern: a prominent high excursion, not an IDLH claim.
        count = int(rng.integers(1, 3))
        events = []
        for _ in range(count):
            start = int(rng.integers(0, n-4*3600))
            rise = int(rng.integers(5, 30*60))
            hold = int(rng.integers(30, 100*60))
            fall = int(rng.integers(60, 45*60))
            amp = float(rng.uniform(0.88, 1.18))
            add_event(curve, rng, start, rise, hold, fall, amp,
                      incomplete_recovery=float(rng.uniform(0, 0.15)))
            events.append({"start_s": start, "rise_s": rise, "hold_s": hold,
                           "fall_s": fall, "amplitude": round(amp, 4)})
        params["high_events"] = events

    # Keep physically interpretable relative levels; allow negative (below baseline).
    curve = np.clip(curve, -0.12, 1.35).astype(np.float32)
    params["curve_min"] = float(np.min(curve))
    params["curve_max"] = float(np.max(curve))
    params["curve_mean"] = float(np.mean(curve))
    return curve, params


def stratified_split(rng: np.random.Generator, labels: np.ndarray) -> np.ndarray:
    split = np.empty(len(labels), dtype="U10")
    for lab in np.unique(labels):
        ids = np.flatnonzero(labels == lab)
        rng.shuffle(ids)
        split[ids[:160]] = "train"
        split[ids[160:180]] = "validation"
        split[ids[180:]] = "test"
    return split


def generate(out_dir: Path, scenarios: int = 1000, seconds: int = SECONDS_PER_DAY,
             batch_size: int = 10, seed: int = 20261125) -> None:
    if scenarios != 1000:
        print(f"NOTE: generating {scenarios} scenarios (default project target is 1,000).")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(5, dtype=np.int8), int(np.ceil(scenarios/5)))[:scenarios]
    rng.shuffle(labels)
    splits = stratified_split(rng, labels)
    metadata = []
    time_seconds = np.arange(seconds, dtype=np.uint32)

    for first in range(0, scenarios, batch_size):
        last = min(first + batch_size, scenarios)
        curves = np.empty((last-first, seconds), dtype=np.float16)
        batch_labels = labels[first:last].copy()
        ids = np.arange(first, last, dtype=np.uint32)
        for row, sid in enumerate(range(first, last)):
            curve, params = make_scenario(int(labels[sid]), rng, seconds)
            curves[row] = curve.astype(np.float16)
            metadata.append({
                "scenario_id": int(sid), "pattern_id": int(labels[sid]),
                "pattern_label": LABELS[int(labels[sid])], "split": str(splits[sid]),
                "data_file": f"data/curves_{first:04d}_{last-1:04d}.npz",
                "row_in_file": row,
                "curve_min": params["curve_min"], "curve_max": params["curve_max"],
                "curve_mean": params["curve_mean"],
                "parameters_json": json.dumps(params, ensure_ascii=False, separators=(",", ":")),
            })
        fname = data_dir / f"curves_{first:04d}_{last-1:04d}.npz"
        np.savez_compressed(fname, curve_norm=curves, labels=batch_labels,
                            scenario_ids=ids, time_seconds=time_seconds,
                            label_names=np.array([LABELS[i] for i in range(5)]))
        print(f"Saved scenarios {first:04d}-{last-1:04d} / {scenarios}")

    df = pd.DataFrame(metadata).sort_values("scenario_id")
    df.to_csv(out_dir / "metadata.csv", index=False, encoding="utf-8-sig")
    config = {
        "dataset": "LabGuardian common normalized curves v1",
        "scenario_count": int(scenarios), "seconds_per_scenario": int(seconds),
        "sampling_interval_seconds": 1, "baseline_adc_reference": BASELINE_ADC,
        "normal_reference_band_adc": [192, 198],
        "curve_norm_definition": "0=baseline ADC 195; 1=one TWA-reference ADC excursion for the selected sensor",
        "sensor_twa_adc_reference": TWA_ADC_REFERENCE,
        "class_counts": {LABELS[i]: int(np.sum(labels == i)) for i in range(5)},
        "split_counts": df["split"].value_counts().to_dict(),
        "per_class_split": {LABELS[i]: df[df.pattern_id == i].split.value_counts().to_dict() for i in range(5)},
        "seed": seed,
        "storage_dtype": "float16; cast to float32 when loading for model training",
        "warning": "Synthetic pattern data only; not calibrated gas concentration, TWA, STEL, or IDLH measurements."
    }
    (out_dir / "dataset_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Generation complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate LabGuardian common curve dataset")
    p.add_argument("--out", default="LabGuardian_dataset_v1")
    p.add_argument("--scenarios", type=int, default=1000)
    p.add_argument("--seconds", type=int, default=SECONDS_PER_DAY)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261125)
    a = p.parse_args()
    generate(Path(a.out), a.scenarios, a.seconds, a.batch_size, a.seed)
