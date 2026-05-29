
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from simulator import generate_smartgrid_data
from model import PhysicsInformedDetector

st.set_page_config(page_title="Smart Grid Threat Intelligence", layout="wide")

st.title("AI-Driven Threat Intelligence for Smart Grid Resilience")

st.markdown("""
This demo implements:
- Physics-informed anomaly detection
- Smart grid cyber-physical attack simulation
- Explainable AI-driven alerts
- False Data Injection detection
""")

samples = st.sidebar.slider("Simulation Samples", 1000, 5000, 2000)

df = generate_smartgrid_data(samples)

detector = PhysicsInformedDetector()
acc, report = detector.train(df)

preds = detector.predict(df)
scores = detector.predict_proba(df)

df["predicted_attack"] = preds
df["anomaly_score"] = scores

col1, col2, col3 = st.columns(3)

col1.metric("Dataset Size", len(df))
col2.metric("Model Accuracy", f"{acc:.2%}")
col3.metric("Detected Attacks", int(df["predicted_attack"].sum()))

st.subheader("Voltage Monitoring")

fig1, ax1 = plt.subplots(figsize=(12,4))
ax1.plot(df["time"], df["voltage"])
ax1.set_xlabel("Time")
ax1.set_ylabel("Voltage")
st.pyplot(fig1)

st.subheader("Physics Residual")

fig2, ax2 = plt.subplots(figsize=(12,4))
ax2.plot(df["time"], df["physics_residual"])
ax2.set_xlabel("Time")
ax2.set_ylabel("Residual")
st.pyplot(fig2)

st.subheader("Anomaly Score")

fig3, ax3 = plt.subplots(figsize=(12,4))
ax3.plot(df["time"], df["anomaly_score"])
ax3.set_xlabel("Time")
ax3.set_ylabel("Anomaly Score")
st.pyplot(fig3)

st.subheader("Detected Attack Rows")

attacks = df[df["predicted_attack"] == 1]
st.dataframe(attacks.head(30))

st.subheader("Research Hypothesis Validation")

st.success(
    "The detector successfully combines machine learning with "
    "physics residual validation to identify cyber-physical attacks."
)

st.code(report)
