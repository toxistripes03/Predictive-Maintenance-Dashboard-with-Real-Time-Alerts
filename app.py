"""Streamlit predictive maintenance dashboard with simulated live readings."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import time
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import FEATURES, LIVE_DATA, THRESHOLD
from src.sensor_generator import generate_live_once
from src.predict import predict_frame
from alerts.alert_service import send_alert

st.set_page_config(page_title="Predictive Maintenance", page_icon="🏭", layout="wide")
st.title("🏭 Predictive Maintenance Dashboard")
st.caption("Synthetic industrial telemetry • Random Forest failure prediction • 24-hour horizon")

with st.sidebar:
    st.header("Controls")
    refresh = st.slider("Refresh interval (seconds)", 2, 30, 5)
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    st.caption(f"Critical alert threshold: {THRESHOLD:.0%}")
    if st.button("Generate new sensor readings", use_container_width=True):
        generate_live_once()
        st.rerun()

if not LIVE_DATA.exists():
    generate_live_once()

try:
    # Auto-refresh adds one new simulated batch per rerun.
    if auto_refresh:
        generate_live_once()
    raw = pd.read_csv(LIVE_DATA).tail(400)
    latest = raw.sort_values("timestamp").groupby("machine_id", as_index=False).tail(1)
    scored = predict_frame(latest)
except Exception as exc:
    st.error(f"Unable to load predictions: {exc}")
    st.info("Generate historical data and train the model before opening the dashboard.")
    st.stop()

total = len(scored)
critical = int((scored["failure_probability"] >= THRESHOLD).sum())
healthy = total - critical
avg_risk = float(scored["failure_probability"].mean()) if total else 0.0
c1, c2, c3, c4 = st.columns(4)
c1.metric("Machines monitored", total)
c2.metric("Healthy / below threshold", healthy)
c3.metric("Critical machines", critical)
c4.metric("Average failure probability", f"{avg_risk:.1%}")

st.subheader("Machine health overview")
display = scored[["machine_id", *FEATURES, "failure_probability", "status"]].copy()
display["failure_probability"] = (display["failure_probability"] * 100).round(1).astype(str) + "%"
st.dataframe(display, use_container_width=True, hide_index=True)

left, right = st.columns(2)
with left:
    fig = px.bar(scored, x="machine_id", y="failure_probability", color="status",
                 range_y=[0, 1], title="Failure probability by machine",
                 labels={"failure_probability": "Probability", "machine_id": "Machine"})
    st.plotly_chart(fig, use_container_width=True)
with right:
    history = raw.copy()
    history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
    metric = st.selectbox("Sensor trend", FEATURES)
    fig2 = px.line(history, x="timestamp", y=metric, color="machine_id",
                   title=f"{metric.replace('_', ' ').title()} over time")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Alerts")
alerts = scored[scored["failure_probability"] >= THRESHOLD]
if alerts.empty:
    st.success("No machines currently exceed the alert threshold.")
else:
    st.error(f"{len(alerts)} machine(s) exceed the {THRESHOLD:.0%} threshold.")
    for _, row in alerts.iterrows():
        st.warning(f"{row['machine_id']}: {row['failure_probability']:.1%} failure probability")
        if st.button(f"Send email alert for {row['machine_id']}", key=f"alert-{row['machine_id']}"):
            ok, message = send_alert(row["machine_id"], float(row["failure_probability"]),
                                     {k: row[k] for k in FEATURES})
            (st.success if ok else st.warning)(message)

st.caption("Educational demo: synthetic data and simulated labels are not validated for operational maintenance decisions.")
if auto_refresh:
    time.sleep(refresh)
    st.rerun()
