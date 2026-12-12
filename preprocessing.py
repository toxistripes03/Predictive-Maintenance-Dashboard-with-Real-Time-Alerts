"""Shared input validation and preprocessing helpers."""
import pandas as pd
from src.config import FEATURES

def clean_sensor_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required sensor fields: {', '.join(missing)}")
    result = frame.copy()
    for col in FEATURES:
        result[col] = pd.to_numeric(result[col], errors="coerce")
        result[col] = result[col].replace([float("inf"), float("-inf")], pd.NA)
    # Conservative physical-range clipping; missing values are imputed by model pipeline.
    bounds = {
        "temperature_c": (-20, 180), "vibration_mms": (0, 50),
        "pressure_psi": (0, 300), "rpm": (0, 10000), "current_a": (0, 500)
    }
    for col, (low, high) in bounds.items():
        result[col] = result[col].clip(low, high)
    return result
