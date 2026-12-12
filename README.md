# Predictive Maintenance Dashboard with Real-Time Alerts

A beginner-friendly end-to-end demonstration using synthetic industrial sensor data, a Random Forest classifier, FastAPI, Streamlit, email alerts, and Docker.

## Sensor metrics
- Temperature (°C)
- Vibration (mm/s)
- Pressure (PSI)
- Rotational speed (RPM)
- Electrical current (A)

## Important data limitation
This project generates synthetic data and synthetic 24-hour failure labels for demonstration. The model is not validated for real industrial use. Replace the generator output with historical equipment telemetry and verified failure timestamps before using predictions operationally.

## Windows setup (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m src.sensor_generator
python -m src.train_model
```

## Run the API
In terminal 1:
```powershell
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```
API docs: http://127.0.0.1:8000/docs

## Run the dashboard
In terminal 2:
```powershell
streamlit run dashboard/app.py
```
Dashboard: http://localhost:8501

## Generate live sensor data separately
```powershell
python -m src.sensor_generator --live --interval 3
```
Stop with Ctrl+C. The dashboard can also generate simulated readings automatically.

## Test a prediction
Send a POST request to http://127.0.0.1:8000/predict:
```json
{
  "machine_id": "MCH-001",
  "temperature_c": 92,
  "vibration_mms": 6.5,
  "pressure_psi": 82,
  "rpm": 1350,
  "current_a": 26
}
```

## Email alerts
1. Configure SMTP variables in `.env`.
2. For Gmail, use an App Password (not your normal account password) with 2-Step Verification enabled.
3. Set `ALERT_FROM`, `ALERT_TO`, `SMTP_USERNAME`, and `SMTP_PASSWORD`.
4. Alerts are sent from the dashboard when you click the send-alert button for a critical machine. A per-machine cooldown prevents repeated messages within the running process.

Never commit `.env` or expose SMTP credentials.

## Docker deployment
Ensure Docker Desktop is running:
```powershell
Copy-Item .env.example .env
docker compose up --build
```
Open:
- Dashboard: http://localhost:8501
- API: http://localhost:8000
- API docs: http://localhost:8000/docs

Stop:
```powershell
docker compose down
```

## Deployment runbook
1. Install Docker Desktop or Docker Engine with Compose.
2. Copy `.env.example` to `.env` and configure email only if needed.
3. Build and start with `docker compose up --build -d`.
4. Check `docker compose ps` and `docker compose logs -f`.
5. Verify API health at `/health` and open the dashboard.
6. Stop with `docker compose down`.
7. Back up `data/` and `models/` if retaining generated history and trained artifacts.

## Model evaluation
The training script saves `models/metrics.json` with classification report, confusion matrix, and ROC-AUC. The chronological holdout is used to reduce temporal leakage. Because the labels and readings are synthetic, reported metrics are illustrative only.

## Known demo simplifications
- The simulator is a local file-based stream, not Kafka.
- Dashboard refresh is polling-based.
- Email sending is user-triggered from the dashboard to avoid unsolicited repeated emails.
- For production, use a durable event broker, persistent alert state, calibrated probabilities, monitoring, authentication, TLS, and verified failure labels.
