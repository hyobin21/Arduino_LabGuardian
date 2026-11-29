from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd

LABELS = {
    0: "normal",
    1: "long_exposure",
    2: "night_exposure",
    3: "repeated_exposure",
    4: "high_alert_pattern",
}
SENSORS = ("mq3", "mq9", "mq135")
TWA_ADC = {"mq3": 995, "mq9": 719, "mq135": 323}
N = 600
DAY = 86400

def smooth_noise(rng, n, scale, knot_seconds):
    """Correlated noise, retaining the interpolation approach in the 24 h generator."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    knot_n = max(3, int(np.ceil(n / max(1, knot_seconds))) + 1)
    xp = np.linspace(0, n - 1, knot_n)
    yp = rng.normal(0.0, scale, knot_n)
    return np.interp(np.arange(n), xp, yp).astype(np.float32)

def make_background(rng):
    """10-minute version of the original offset + slow drift + colored/white noise."""
    offset = rng.uniform(-0.045, 0.035)
    slow = smooth_noise(rng, N, rng.uniform(0.003, 0.018),
                        int(rng.integers(90, 240)))
    colored = smooth_noise(rng, N, rng.uniform(0.002, 0.012),
                           int(rng.integers(12, 70)))
    white = rng.normal(0.0, rng.uniform(0.0008, 0.004), N).astype(np.float32)
    x = (offset + slow + colored + white).astype(np.float32)

    # Normal windows may contain harmless transient variations and occasional spikes.
    for _ in range(int(rng.integers(0, 5))):
        start = int(rng.integers(0, N - 2))
        rise = int(rng.integers(2, 18))
        hold = int(rng.integers(0, 20))
        fall = int(rng.integers(4, 42))
        amp = float(rng.uniform(0.015, 0.24))
        add_event(x, rng, start, rise, hold, fall, amp,
                  incomplete_recovery=float(rng.uniform(0.0, 0.08)),
                  roughness=(0.003, 0.025))
    if rng.random() < 0.35:
        start = int(rng.integers(0, N - 3))
        add_event(x, rng, start, int(rng.integers(2, 6)),
                  int(rng.integers(0, 5)), int(rng.integers(3, 12)),
                  float(rng.uniform(0.08, 0.38)),
                  incomplete_recovery=0.0, roughness=(0.002, 0.02))
    return x

def add_event(curve, rng, start, rise_s, hold_s, fall_s, amplitude,
              incomplete_recovery=0.0, roughness=(0.002, 0.035)):
    """Asymmetric rise, uneven hold, recovery and local roughness from the v1 generator."""
    start = int(np.clip(start, 0, len(curve) - 1))
    rise_s = max(1, int(rise_s))
    hold_s = max(0, int(hold_s))
    fall_s = max(1, int(fall_s))
    end = min(len(curve), start + rise_s + hold_s + fall_s)
    if end <= start:
        return None

    total = end - start
    rise_end = min(rise_s, total)
    hold_end = min(rise_s + hold_s, total)
    shape = np.zeros(total, dtype=np.float32)

    rise_power = rng.uniform(0.55, 2.3)
    fall_power = rng.uniform(0.55, 2.4)
    u = np.linspace(0.0, 1.0, rise_end, endpoint=False, dtype=np.float32)
    shape[:rise_end] = np.power(u, rise_power)

    if hold_end > rise_end:
        m = hold_end - rise_end
        plateau = np.ones(m, dtype=np.float32)
        plateau += smooth_noise(rng, m, rng.uniform(0.008, 0.085),
                                max(5, int(rng.integers(8, 65))))
        if rng.random() < 0.75 and m > 12:
            phase = rng.uniform(0, 2 * np.pi)
            period = rng.uniform(8, max(12, min(120, m * 2)))
            plateau += rng.uniform(0.005, 0.055) * np.sin(
                np.arange(m, dtype=np.float32) * (2 * np.pi / period) + phase
            )
        for _ in range(int(rng.integers(0, 4))):
            if m < 12:
                break
            center = rng.uniform(0, m)
            width = rng.uniform(max(3, m * 0.015), max(4, m * 0.18))
            depth = rng.uniform(0.04, 0.35)
            idx = np.arange(m, dtype=np.float32)
            plateau -= depth * np.exp(-0.5 * ((idx - center) / width) ** 2)
        shape[rise_end:hold_end] = np.clip(plateau, 0.45, 1.25)

    if total > hold_end:
        m = total - hold_end
        v = np.linspace(0.0, 1.0, m, endpoint=True, dtype=np.float32)
        recovery = np.power(np.maximum(0.0, 1.0 - v), fall_power)
        if incomplete_recovery > 0:
            recovery = incomplete_recovery + (1.0 - incomplete_recovery) * recovery
        shape[hold_end:] = recovery

    local_scale = float(rng.uniform(*roughness))
    shape += smooth_noise(rng, total, local_scale, max(5, int(total / 5)))
    shape = np.clip(shape, 0.0, 1.3)
    curve[start:end] += (amplitude * shape).astype(np.float32)
    return (start, end)

def add_annotation(mask, span, label):
    if span:
        a, b = span
        mask[a:b] = int(label)

def random_clock(rng, night=False):
    if night:
        if rng.random() < 0.5:
            return int(rng.integers(0, 6 * 3600 - 600))
        return int(rng.integers(22 * 3600, 24 * 3600 - 600))
    return int(rng.integers(0, DAY - 600))

def make_scenario(label, rng):
    x = make_background(rng)
    mask = np.zeros(N, dtype=np.uint8)
    events = []
    params = {}

    if label == 0:
        # Small variations are intentionally not annotated as exposure events.
        clock = random_clock(rng, night=False)
        params = {"design": "baseline_drift_noise_benign_excursions"}

    elif label == 1:
        # One broad, sustained within-window excursion; duration ranges are designed
        # for a 10-minute observation and are NOT mechanically divided by 144.
        clock = random_clock(rng, night=False)
        start = int(rng.integers(0, 100))
        rise = int(rng.integers(25, 100))
        hold = int(rng.integers(250, 470))
        fall = int(rng.integers(35, 150))
        amp = float(rng.uniform(0.38, 0.92))
        span = add_event(
            x, rng, start, rise, hold, fall, amp,
            incomplete_recovery=float(rng.uniform(0.0, 0.22))
        )
        add_annotation(mask, span, label)
        if span:
            events.append({"start_s": span[0], "end_s": span[1], "amplitude": round(amp, 4)})
        # Optional low-amplitude plateau disturbance / secondary shoulder.
        if rng.random() < 0.35:
            s2 = min(560, start + rise + int(rng.integers(80, 260)))
            a2 = float(rng.uniform(0.04, 0.18))
            sp2 = add_event(x, rng, s2, int(rng.integers(5, 25)),
                            int(rng.integers(5, 35)), int(rng.integers(10, 45)),
                            a2, incomplete_recovery=float(rng.uniform(0.1, 0.4)))
            if sp2:
                add_annotation(mask, sp2, label)
                events.append({"start_s": sp2[0], "end_s": sp2[1],
                               "amplitude": round(a2, 4), "kind": "secondary"})
        params = {"design": "single_sustained_rise_plateau_recovery",
                  "rise_s": rise, "hold_s": hold, "fall_s": fall,
                  "amplitude": round(amp, 4)}

    elif label == 2:
        # Night class: short-to-medium event(s) during 22:00-06:00.
        # A broad long-exposure morphology takes precedence over this label.
        clock = random_clock(rng, night=True)
        count = int(rng.choice([1, 1, 1, 2]))
        for _ in range(count):
            start = int(rng.integers(0, 490))
            rise = int(rng.integers(8, 38))
            hold = int(rng.integers(20, 115))
            fall = int(rng.integers(18, 75))
            amp = float(rng.uniform(0.25, 0.78))
            span = add_event(
                x, rng, start, rise, hold, fall, amp,
                incomplete_recovery=float(rng.uniform(0.0, 0.20))
            )
            add_annotation(mask, span, label)
            if span:
                events.append({"start_s": span[0], "end_s": span[1],
                               "amplitude": round(amp, 4)})
        params = {"design": "night_clock_short_medium_exposure_event",
                  "night_interval": "22:00-06:00", "event_count_generated": count}

    elif label == 3:
        # Repeated irregular events; event starts and amplitudes are not periodic copies.
        clock = random_clock(rng, night=False)
        count = int(rng.integers(2, 6))
        candidate_starts = np.sort(rng.choice(np.arange(0, 540), size=count, replace=False))
        # Keep at least a modest gap between onset times without forcing equal periods.
        starts = []
        for s in candidate_starts:
            if not starts or s - starts[-1] >= 35:
                starts.append(int(s))
        while len(starts) < 2:
            starts.append(int(rng.integers(0, 540)))
            starts = sorted(set(starts))
        for start in starts:
            rise = int(rng.integers(4, 24))
            hold = int(rng.integers(8, 42))
            fall = int(rng.integers(14, 75))
            amp = float(rng.uniform(0.24, 0.78))
            span = add_event(
                x, rng, start, rise, hold, fall, amp,
                incomplete_recovery=float(rng.uniform(0.05, 0.42))
            )
            add_annotation(mask, span, label)
            if span:
                events.append({"start_s": span[0], "end_s": span[1],
                               "amplitude": round(amp, 4)})
        params = {"design": "irregular_repeated_exposure_events",
                  "event_count_generated": len(starts)}

    else:
        # High-alert pattern: steep, prominent excursions; NOT an IDLH classifier.
        clock = random_clock(rng, night=False)
        count = int(rng.choice([1, 1, 1, 2]))
        for _ in range(count):
            start = int(rng.integers(0, 530))
            rise = int(rng.integers(3, 20))
            hold = int(rng.integers(12, 85))
            fall = int(rng.integers(18, 105))
            amp = float(rng.uniform(0.78, 1.30))
            span = add_event(
                x, rng, start, rise, hold, fall, amp,
                incomplete_recovery=float(rng.uniform(0.0, 0.16)),
                roughness=(0.004, 0.045)
            )
            add_annotation(mask, span, label)
            if span:
                events.append({"start_s": span[0], "end_s": span[1],
                               "amplitude": round(amp, 4)})
        params = {"design": "high_amplitude_rapid_rise_event",
                  "event_count_generated": count}

    x = np.clip(x, -0.12, 1.55).astype(np.float32)
    sensor = str(rng.choice(SENSORS))
    baseline = float(rng.uniform(145, 305))
    adc = np.clip(np.rint(baseline + x * (TWA_ADC[sensor] - 195)), 0, 1023).astype(np.uint16)

    meta = {
        "pattern_id": int(label),
        "pattern_label": LABELS[int(label)],
        "sensor": sensor,
        "baseline_adc": round(baseline, 2),
        "window_start_clock_seconds": int(clock),
        "window_start_hour": round(clock / 3600.0, 4),
        "sampling_hz": 1,
        "duration_seconds": N,
        "event_count": len(events),
        "event_spans_json": json.dumps(events, ensure_ascii=False, separators=(",", ":")),
        "curve_min": float(x.min()),
        "curve_max": float(x.max()),
        "curve_mean": float(x.mean()),
        "parameters_json": json.dumps(params, ensure_ascii=False, separators=(",", ":"))
    }
    return x, adc, mask, meta

def main(out: Path, per_class: int, seed: int, batch_size: int):
    out.mkdir(parents=True, exist_ok=True)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    labels = np.repeat(np.arange(5, dtype=np.uint8), per_class)
    rng.shuffle(labels)

    splits = np.empty(len(labels), dtype="U10")
    for k in range(5):
        ids = np.flatnonzero(labels == k)
        rng.shuffle(ids)
        n = len(ids)
        splits[ids[:int(n * 0.8)]] = "train"
        splits[ids[int(n * 0.8):int(n * 0.9)]] = "validation"
        splits[ids[int(n * 0.9):]] = "test"

    metadata = []
    seen_hashes = set()
    for first in range(0, len(labels), batch_size):
        last = min(first + batch_size, len(labels))
        curves = np.empty((last-first, N), dtype=np.float16)
        adcs = np.empty((last-first, N), dtype=np.uint16)
        masks = np.empty((last-first, N), dtype=np.uint8)

        for row, sid in enumerate(range(first, last)):
            curve, adc, mask, m = make_scenario(int(labels[sid]), rng)
            digest = hashlib.sha256(np.round(curve, 4).astype(np.float16).tobytes()).hexdigest()
            if digest in seen_hashes:
                raise RuntimeError(f"Duplicate curve detected at scenario_id={sid}")
            seen_hashes.add(digest)
            curves[row] = curve.astype(np.float16)
            adcs[row] = adc
            masks[row] = mask
            m.update({"scenario_id": int(sid), "split": str(splits[sid])})
            metadata.append(m)

        np.savez_compressed(
            data_dir / f"windows_{first:05d}_{last-1:05d}.npz",
            curve_norm=curves,
            adc_values=adcs,
            timestep_labels=masks,
            labels=labels[first:last],
            scenario_ids=np.arange(first, last, dtype=np.uint32),
            time_seconds=np.arange(N, dtype=np.uint16)
        )
        print(f"Generated {last:,}/{len(labels):,} windows", flush=True)

    meta = pd.DataFrame(metadata).sort_values("scenario_id").reset_index(drop=True)
    meta.to_csv(out / "metadata.csv", index=False, encoding="utf-8-sig")
    cfg = {
        "dataset": "LabGuardian independent 10-minute window dataset v3",
        "source_reference": "24-hour v1 generator: baseline/noise and asymmetric event geometry retained; event duration and timing ranges redesigned for a 600-second observation window.",
        "window_seconds": N,
        "sampling_interval_seconds": 1,
        "scenario_count": int(len(labels)),
        "scenarios_per_class": int(per_class),
        "batch_size": int(batch_size),
        "total_time_series_points": int(len(labels) * N),
        "class_counts": {LABELS[i]: int(np.sum(labels == i)) for i in range(5)},
        "split_counts": meta["split"].value_counts().to_dict(),
        "per_class_split": {
            LABELS[i]: meta.loc[meta.pattern_id == i, "split"].value_counts().to_dict()
            for i in range(5)
        },
        "sensors": list(SENSORS),
        "baseline_adc_range": [float(meta.baseline_adc.min()), float(meta.baseline_adc.max())],
        "normalized_curve": "curve_norm=0 is nominal baseline; curve_norm=1 is one configured sensor TWA-reference ADC excursion. This is a simulation scale, not ppm.",
        "night_interval": "22:00-06:00",
        "class_semantics": {
            "normal": "baseline drift/noise, benign small excursions, occasional moderate transient",
            "long_exposure": "one broad sustained rise/plateau/recovery within the 10-minute window",
            "night_exposure": "one or two short-to-medium exposure events with a nighttime window clock; broad long morphology is assigned to long_exposure",
            "repeated_exposure": "two to five irregularly spaced exposure-like rises with varied amplitudes and incomplete recoveries",
            "high_alert_pattern": "one or two rapid, prominent high-amplitude events; not an IDLH determination"
        },
        "window_label_rule": "Exactly one dominant scenario label per 10-minute window. Per-second event annotations are stored separately in timestep_labels.",
        "cross_window_rule": "No joining or merging of consecutive windows in this dataset or classifier. The app handles consecutive predictions.",
        "split_rule": "Independent synthetic windows are stratified by class into train/validation/test; generated with one fixed seed.",
        "warning": "Synthetic normalized curves and illustrative ADC mapping only. Not calibrated ppm, real sensor accuracy, TWA/STEL/IDLH compliance, or a certified safety alarm.",
        "seed": int(seed),
        "storage_dtype": {"curve_norm": "float16", "adc_values": "uint16", "timestep_labels": "uint8"}
    }
    (out / "dataset_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Dataset generation complete.", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=".")
    p.add_argument("--per-class", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--batch-size", type=int, default=250)
    a = p.parse_args()
    main(Path(a.out), a.per_class, a.seed, a.batch_size)
