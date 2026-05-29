# Autonomous Predictive Threat Intelligence (APTI) for Smart Grids

This project implements an **Autonomous Predictive Threat Intelligence (APTI)** cyber-physical defense framework for smart power grids. It combines a **Physics-Informed Spatio-Temporal Graph Neural Network (PI-STGNN)** with **RFC 3161 Tamper-Evident Logging** to detect, estimate, and audit cyber-physical attacks.

---

## 📖 Research Hypothesis & Thesis Objectives

The software prototype demonstrates the core hypothesis of the PhD thesis:
> *"Integrating power grid physical constraints directly into deep learning losses improves cyber-attack detection accuracy, reduces false alarms, and reconstitutes grid states accurately under malicious telemetry spoofing."*

### Thesis Objectives Mapping
| Thesis Objective | Code Component | Purpose |
| :--- | :--- | :--- |
| **RO1: Physics-Informed Anomaly Detection** | [model_stgnn.py](file:///d:/Nanna%20PHD%20project/smartgrid_demo/model_stgnn.py) | Combines graph neural networks with Kirchhoff's laws ($L_{phy}$) to flag physically impossible SCADA readings. |
| **RO2: High-Fidelity Co-Simulation** | [co_simulation.py](file:///d:/Nanna%20PHD%20project/smartgrid_demo/co_simulation.py) | Simulates real-time power flows, network communication delays, and injection attacks. |
| **RO3: Explanatory Forensics & Auditing** | [forensics.py](file:///d:/Nanna%20PHD%20project/smartgrid_demo/forensics.py) | Anchors anomalous alerts to public/local TSAs using cryptographic timestamps to prevent log scrubbing. |

---

## 🛠️ Step-by-Step Architecture Pipeline

The APTI framework runs as a 5-step pipelined process:

```mermaid
graph TD
    A[Step 1: Co-Simulation] -->|SCADA & PMU Telemetry| B[Step 2: Graph Engineering]
    B -->|PyG Graph Windows| C[Step 3: PI-STGNN Analysis]
    C -->|Detected Threat Logs| D[Step 4: RFC 3161 Forensics]
    C -->|Physics Residuals| D
    D -->|Real-Time Data Streams| E[Step 5: Streamlit Visual Dashboard]
```

### Step 1: Cyber-Physical Co-Simulation (`co_simulation.py`)
This script acts as the master simulation orchestrator to generate grid states under attack:
1. **Power Flow Solver:** Integrates `PYPOWER`'s Newton-Raphson solver to compute physically consistent voltage magnitudes ($|V|$), phase angles ($\theta$), and power flows ($P, Q$) for a 9-Bus grid.
2. **Dynamic Attack Injection:**
   * **FDI Attack (Buses 5):** Spoofs telemetry readings (voltage and active power) to show high values, simulating data manipulation.
   * **Breaker Manipulation (Line 4-5):** Physically trips the breaker but spoofs SCADA feedback to show the line is closed ($1.0$).
   * **Load Altering Attack (Bus 8):** Injects a massive load surge (2.2x increase) to trigger physical grid stresses.
3. **HELICS Communication:** Uses `grid_federate.json` and `network_federate.json` with strict input type checks. If the local HELICS broker is missing, it falls back to a software co-simulation loop automatically.

---

### Step 2: Graph Data Engineering (`graph_data.py`)
This step transforms raw numerical CSV/SCADA data into PyTorch Geometric (PyG) Graph objects:
1. **Admittance Matrix ($Y_{bus}$):** Parses the MATPOWER Case 9 configuration and calculates the complex bus admittance matrix $Y_{bus} = G + jB$.
2. **Graph Modeling:**
   * **Nodes ($x$):** Represent the 9 buses. Features are normalized voltage magnitude, phase angle, active power, and reactive power.
   * **Edges (`edge_index`):** Represent transmission lines (non-zero entries in $Y_{bus}$).
   * **Edge Attributes (`edge_attr`):** Include line conductance ($G_{ij}$), susceptance ($B_{ij}$), resistance ($R_{ij}$), and reactance ($X_{ij}$).
3. **Normalization:** Normalizes the grid values with standard normal distribution statistics.

---

### Step 3: Physics-Informed GNN Inference (`model_stgnn.py`)
Applies the deep learning model with structural physics equations:
1. **Spatio-Temporal Graph Recurrence:** Uses `GConvGRUCell` to replace standard matrix multiplications with graph convolutions ($GCNConv$), tracking spatial grid topology and sequence relationships over a 10-step sliding window.
2. **Dual-Head Output Model:**
   * **Classifier Head:** Outputs the probability (logit) of a cyber-attack.
   * **State Estimation Head:** Reconstructs the true physical values ($V, \theta, P, Q$) for all 9 buses to filter out spoofed readings.
3. **AC Power Mismatch Loss ($L_{phy}$):** Formulates differentiable equations in PyTorch to compute active and reactive power flow mismatch at each bus based on Kirchhoff's current and voltage laws:
   $$P_i^{calc} = |V_i| \sum_{j=1}^9 |V_j| (G_{ij}\cos(\theta_i - \theta_j) + B_{ij}\sin(\theta_i - \theta_j))$$
   $$Q_i^{calc} = |V_i| \sum_{j=1}^9 |V_j| (G_{ij}\sin(\theta_i - \theta_j) - B_{ij}\cos(\theta_i - \theta_j))$$
   $$L_{phy} = \frac{1}{9}\sum_{i=1}^9 [ (P_i - P_i^{calc})^2 + (Q_i - Q_i^{calc})^2 ]$$
4. **Physics-Regularized Training Loss:**
   $$L_{total} = L_{data} + \lambda_{phy} L_{phy}$$
   where $L_{data}$ combines classification BCE and state reconstruction MSE.

---

### Step 4: Cryptographic Cyber Forensics (`forensics.py`)
Secures alerts against post-intrusion log wiping by malicious actors:
1. **RFC 3161 Timestamping:** Generates a SHA-256 hash of the JSON alert file and queries an RFC 3161 Time Stamping Authority (TSA) via HTTP POST. If offline, it signs the log using local self-signed private keys.
2. **CVE-2025-52556 Security Patch:** Enforces X.509 signature verification. A custom Python validator extracts the TSA's certificate chain and verifies that the leaf certificate possesses the **Extended Key Usage (EKU) for Time Stamping** (OID `1.3.6.1.5.5.7.3.8`). This blocks signature verification bypass attempts where dummy signatures are appended under unrelated certificates.

---

### Step 5: Visual Dashboard Presentation (`app.py`)
Launches a responsive Streamlit UI to visualize and play back the simulation:
1. **Glassmorphism CSS Theme:** Custom CSS overrides for a dark, professional visual look.
2. **Network Topology Map:** Renders a 9-bus grid layout where tripped lines are highlighted as red dashed lines.
3. **Live Playback Controls:** Offers auto-play, timeline scrubbing, speed control, and real-time inference graphing.
4. **State Reconstitution Table:** Shows live comparisons between reported telemetry and PI-STGNN reconstructions, highlighting the exact differences during attacks.

---

## 🚀 Execution & Verification Guide

Follow these steps to run and interact with the application:

### Step 1: Train the GNN Model
To train the model and build the normalizer stats:
```bash
python train_stgnn.py
```
*Expected output: Validation Accuracy converges to 100.00%, creating `stgnn_model.pth` and `graph_engineer.pkl` in the workspace.*

### Step 2: Launch the Dashboard UI
Start the Streamlit application:
```bash
streamlit run app.py
```
*Streamlit will launch a browser window at `http://localhost:8501`.*

### Step 3: Run Interactive Verification Checklists
1. **Inject Anomalies:** Turn the **"Inject Anomalies in Telemetry"** toggle **ON** in the sidebar.
2. **Observe Physics Mismatch Chart:** Look at the orange line graph. During normal states (steps 0–400), it sits at zero. During the FDI attack (steps 400–600) and breaker trip (steps 1000–1200), the residual **spikes up**, proving that the data violates Kirchhoff's grid constraints.
3. **Inspect Topology:** Drag the slider to **Step 1050** (during Breaker Trip). On the topology map, the transmission line between Bus 4 and Bus 5 will turn **red and dashed**, indicating that the breaker has tripped physically (even though the SCADA reports tried to hide it).
4. **Verify State Estimation:** Move the slider to **Step 450** (during FDI). Look at the State Estimation table; observe how the GNN successfully reconstructs the true Bus 5 voltage, stripping away the spoofed telemetry.
5. **Verify Tamper Protection:** Select an alert step from the dropdown at the bottom, and click **"Simulate Log Tampering Attempt"**. The JSON log file is modified, and the console immediately flags a **❌ Integrity Verification: FAILED (TAMPERING DETECTED!)** alert, proving the logs cannot be altered.
