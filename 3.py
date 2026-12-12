import os
import time
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")
st.title("⚙️ Predictive Maintenance Dashboard")
st.caption("Live simulated equipment telemetry • Random Forest • 24-hour failure-risk estimate")

threshold = st.sidebar.slider("Alert threshold", 0.10, 0.99, 0.70, 0.01)
refresh = st.sidebar.selectbox("Refresh interval", [2, 5, 10, 15], index=1)
auto = st.sidebar.checkbox("Auto refresh", value=True)

try:
    response = requests.get(f"{API_URL}/readings?limit=250", timeout=4)
    response.raise_for_status()
    df = pd.DataFrame(response.json())
except Exception as exc:
    st.error(f"Cannot reach API at {API_URL}: {exc}")
    st.info("Start the services with `docker compose up --build`.")
    st.stop()

if df.empty:
    st.warning("Waiting for the first sensor readings. Keep the simulator running.")
else:
    latest = df.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Failure probability", f"{latest['failure_probability']:.1%}")
    c2.metric("Equipment status", "ALERT" if latest["failure_probability"] >= threshold else "NORMAL")
    c3.metric("Readings received", f"{len(df)}")

    if latest["failure_probability"] >= threshold:
        st.error("⚠️ High predicted failure risk. Inspect equipment and schedule maintenance.")
    else:
        st.success("No high-risk condition detected in the latest reading.")

    st.subheader("Live sensor values")
    sensor_cols = st.columns(5)
    sensor_names = ["temperature", "vibration", "pressure", "rpm", "humidity"]
    labels = ["Temperature (°C)", "Vibration (mm/s)", "Pressure (bar)", "RPM", "Humidity (%)"]
    for col, name, label in zip(sensor_cols, sensor_names, labels):
        col.metric(label, f"{latest[name]:.1f}")

    st.subheader("Failure probability over time")
    chart = df.set_index(pd.to_datetime(df["timestamp"]))[["failure_probability"]]
    st.line_chart(chart)

    st.subheader("Sensor trends")
    st.line_chart(df.set_index(pd.to_datetime(df["timestamp"]))[sensor_names])

    st.subheader("Recent alerts")
    alerts = df[df["failure_probability"] >= threshold].tail(20)
    if alerts.empty:
        st.write("No readings above the dashboard threshold.")
    else:
        st.dataframe(alerts[["timestamp"] + sensor_names + ["failure_probability"]], use_container_width=True)

    st.subheader("Recent telemetry")
    st.dataframe(df.tail(20).iloc[::-1], use_container_width=True)

st.caption("Demo note: training labels and incoming readings are synthetic. Validate with real, time-based labeled equipment data before operational use.")
if auto:
    time.sleep(refresh)
    st.rerun()
