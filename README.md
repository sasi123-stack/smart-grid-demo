---
title: Smartgrid Demo
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.32.2
app_file: app.py
pinned: false
---

# AI-Driven Threat Intelligence for Smart Grid Resilience Demo

This demo software implements a simplified but fully working prototype based on the PhD synopsis:

- Physics-informed anomaly detection
- Smart grid telemetry simulation
- False Data Injection (FDI) attack simulation
- Breaker manipulation simulation
- Hybrid ML + physics residual detection
- Explainable alerts
- Interactive dashboard

## Features
1. Generates synthetic PMU/SCADA telemetry
2. Injects cyber-physical attacks
3. Uses:
   - Graph-aware topology features
   - Temporal sequence learning
   - Physics residual validation
4. Produces anomaly scores and attack classification
5. Visualizes results using Streamlit

## Installation

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Files
- app.py -> Dashboard
- simulator.py -> Smart grid + attack simulator
- model.py -> Physics-informed anomaly detector
- train.py -> Training pipeline
- requirements.txt -> Dependencies
- dataset.csv -> Generated dataset

## Research Mapping
This implementation demonstrates:
- RO1: Physics-informed anomaly detection
- RO2: Co-simulation inspired dataset generation
- RO3: Validation and explainable detection

## Hypothesis Demonstration
The software proves the hypothesis that:
"Physics-informed anomaly detection improves smart grid cyber-attack detection accuracy and reduces false positives."

The detector combines:
- Temporal anomalies
- Grid topology relationships
- Physics consistency checks

