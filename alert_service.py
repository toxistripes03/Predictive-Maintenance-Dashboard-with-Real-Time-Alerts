"""SMTP email alert helper with a per-machine cooldown."""
import os
import smtplib
import time
from email.message import EmailMessage
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
_last_sent = {}
THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))
COOLDOWN = int(os.getenv("ALERT_COOLDOWN_SECONDS", "1800"))

def send_alert(machine_id: str, probability: float, readings: dict) -> tuple[bool, str]:
    if probability < THRESHOLD:
        return False, "Below alert threshold"
    now = time.time()
    if now - _last_sent.get(machine_id, 0) < COOLDOWN:
        return False, "Alert suppressed by cooldown"
    required = ["SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD", "ALERT_FROM", "ALERT_TO"]
    config = {key: os.getenv(key, "") for key in required}
    missing = [key for key, value in config.items() if not value]
    if missing:
        return False, "Email not configured; set " + ", ".join(missing) + " in .env"
    msg = EmailMessage()
    msg["Subject"] = f"Predictive maintenance alert: {machine_id}"
    msg["From"] = config["ALERT_FROM"]
    msg["To"] = config["ALERT_TO"]
    msg.set_content(
        f"Machine: {machine_id}\nFailure probability within 24 hours: {probability:.1%}\n"
        f"Readings: {readings}\nPlease inspect the equipment."
    )
    try:
        with smtplib.SMTP(config["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))) as server:
            server.starttls()
            server.login(config["SMTP_USERNAME"], config["SMTP_PASSWORD"])
            server.send_message(msg)
        _last_sent[machine_id] = now
        return True, "Email alert sent"
    except Exception as exc:
        return False, f"Email sending failed: {exc}"
