"""Generate reproducible synthetic industrial sensor history and live readings."""
import argparse
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from src.config import DATA_DIR, HISTORICAL_DATA, LIVE_DATA, FEATURES

MACHINES = ["MCH-001", "MCH-002", "MCH-003", "MCH-004"]

def make_reading(rng, machine_id, timestamp, degradation=0.0):
    # Degradation gradually pushes readings toward riskier operating conditions.
    temperature = rng.normal(68 + 22 * degradation, 4)
    vibration = rng.normal(2.2 + 5.0 * degradation, 0.45)
    pressure = rng.normal(100 - 18 * degradation, 5)
    rpm = rng.normal(1500 - 170 * degradation, 35)
    current = rng.normal(18 + 8 * degradation, 1.8)
    values = [temperature, vibration, pressure, rpm, current]
    # Occasional missing measurements emulate telemetry gaps.
    if rng.random() < 0.025:
        values[int(rng.integers(0, len(values)))] = np.nan
    return {
        "timestamp": timestamp.isoformat(),
        "machine_id": machine_id,
        **dict(zip(FEATURES, values))
    }

def failure_probability(row):
    # Synthetic label-generating relationship, used only to create training labels.
    t = 1 / (1 + np.exp(-np.nan_to_num((row["temperature_c"] - 82) / 5)))
    v = 1 / (1 + np.exp(-np.nan_to_num((row["vibration_mms"] - 4.0) / 1.0)))
    p = 1 / (1 + np.exp(-np.nan_to_num((90 - row["pressure_psi"]) / 8)))
    c = 1 / (1 + np.exp(-np.nan_to_num((row["current_a"] - 23) / 2)))
    return min(0.97, max(0.01, 0.04 + 0.34*t + 0.36*v + 0.18*p + 0.12*c))

def generate_history(rows_per_machine=2500, seed=42):
    rng = np.random.default_rng(seed)
    records = []
    start = datetime.now(timezone.utc) - timedelta(days=rows_per_machine / 24)
    for machine in MACHINES:
        for i in range(rows_per_machine):
            # Repeating wear cycles create gradual degradation and recovery after service.
            phase = (i % 1200) / 1200
            degradation = min(1.0, phase * 1.15)
            ts = start + timedelta(hours=i)
            row = make_reading(rng, machine, ts, degradation)
            records.append(row)
    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    # Label a failure in the next 24 hours using the synthetic risk process.
    probs = df.apply(failure_probability, axis=1).to_numpy()
    # A probabilistic future event proxy. This is synthetic demonstration data,
    # not an observed industrial failure record.
    rng2 = np.random.default_rng(seed + 1)
    events = rng2.random(len(df)) < probs
    labels = np.zeros(len(df), dtype=int)
    for idx in np.flatnonzero(events):
        lo, hi = max(0, idx - 23), idx + 1
        labels[lo:hi] = 1
    df["failure_within_24h"] = labels
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(HISTORICAL_DATA, index=False)
    print(f"Saved {len(df):,} historical rows to {HISTORICAL_DATA}")
    print(df["failure_within_24h"].value_counts().rename("rows"))
    return df

def generate_live_once():
    rng = np.random.default_rng()
    now = datetime.now(timezone.utc)
    records = []
    for machine in MACHINES:
        degradation = rng.uniform(0.05, 1.0)
        records.append(make_reading(rng, machine, now, degradation))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(LIVE_DATA, mode="a", header=not LIVE_DATA.exists(), index=False)
    return frame

def run_live(interval=3):
    print("Generating live sensor readings. Press Ctrl+C to stop.")
    while True:
        frame = generate_live_once()
        print(frame[["machine_id", *FEATURES]].to_string(index=False))
        time.sleep(interval)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rows-per-machine", type=int, default=2500)
    parser.add_argument("--interval", type=float, default=3)
    args = parser.parse_args()
    if args.live:
        run_live(args.interval)
    else:
        generate_history(args.rows_per_machine)
