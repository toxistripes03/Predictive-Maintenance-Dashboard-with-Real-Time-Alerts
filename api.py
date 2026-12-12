"""FastAPI model-serving endpoints."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from src.config import FEATURES
from src.predict import predict_frame

app = FastAPI(title="Predictive Maintenance API", version="1.0.0")

class SensorReading(BaseModel):
    machine_id: str = "MCH-001"
    temperature_c: float | None = Field(default=None)
    vibration_mms: float | None = Field(default=None)
    pressure_psi: float | None = Field(default=None)
    rpm: float | None = Field(default=None)
    current_a: float | None = Field(default=None)

@app.get("/health")
def health():
    return {"status": "ok", "service": "predictive-maintenance-api"}

@app.post("/predict")
def predict(reading: SensorReading):
    try:
        frame = pd.DataFrame([reading.model_dump()])
        result = predict_frame(frame).iloc[0]
        return {
            "machine_id": reading.machine_id,
            "failure_probability": float(result["failure_probability"]),
            "status": str(result["status"]),
            "alert": bool(result["alert"]),
            "prediction_horizon": "24 hours"
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
