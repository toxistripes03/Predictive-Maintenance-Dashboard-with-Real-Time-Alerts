from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
HISTORICAL_DATA = DATA_DIR / "historical_sensor_data.csv"
LIVE_DATA = DATA_DIR / "live_sensor_data.csv"
MODEL_PATH = MODEL_DIR / "random_forest_model.joblib"
FEATURES = ["temperature_c", "vibration_mms", "pressure_psi", "rpm", "current_a"]
THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))
API_URL = os.getenv("API_URL", "http://localhost:8000")
