"""Load the trained model and score sensor readings."""
from joblib import load
import pandas as pd
from src.config import MODEL_PATH, FEATURES
from src.preprocessing import clean_sensor_frame

def predict_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python -m src.train_model")
    clean = clean_sensor_frame(frame)
    model = load(MODEL_PATH)
    result = frame.copy()
    result["failure_probability"] = model.predict_proba(clean[FEATURES])[:, 1]
    result["alert"] = result["failure_probability"] >= 0.70
    result["status"] = result["failure_probability"].map(
        lambda p: "CRITICAL" if p >= 0.70 else ("WARNING" if p >= 0.40 else "NORMAL")
    )
    return result
