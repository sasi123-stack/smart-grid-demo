# Autonomous Predictive Threat Intelligence (APTI) for Smart Grids

This project implements an **Autonomous Predictive Threat Intelligence (APTI)** cyber-physical defense framework for smart power grids. It combines a **Physics-Informed Spatio-Temporal Graph Neural Network (PI-STGNN)** with **RFC 3161 Tamper-Evident Logging** to detect, estimate, and audit cyber-physical attacks.

---

## 📖 Research Hypothesis & Mapping
The software prototype demonstrates the core hypothesis of the PhD thesis:
> *"Physics-informed anomaly detection improves smart grid cyber-attack detection accuracy, reduces false positives, and isolates malicious data spoofing."*

It maps directly to the following Research Objectives (ROs):
*   **RO1 (Physics-Informed Anomaly Detection):** Combines machine learning with grid physics (Kirchhoff's current and voltage laws) to identify data that violates physical constraints.
*   **RO2 (High-Fidelity Co-Simulation):** Co-simulates grid telemetry (voltages, angles, active/reactive power injections) and network communications (latency, breaker status reporting) under attack scenarios.
*   **RO3 (Explainable Warnings & Forensics):** Generates cryptographically anchored alerts secured against tampering and log wiping.

---

## 🛠️ Architecture & System Design

The framework is divided into four main phases:

```mermaid
graph TD
    A[Phase 1: Co-Simulation] -->|Raw Telemetry| B[Phase 2: Graph Data Engineering]
    B -->|PyG Graph Windows| C[Phase 3: Physics-Informed STGNN]
    C -->|Detected Anomalies| D[Phase 4: Forensics Console]
    C -->|Physics Residuals| D
```

### Phase 1: Cyber-Physical Co-Simulation (`co_simulation.py`)
This script serves as the master orchestrator. It co-simulates the grid and communication network:
*   **Power Flow Solver:** Integrates `PYPOWER`'s Newton-Raphson solver to compute physically consistent voltage magnitudes ($|V|$), phase angles ($\theta$), and power flows ($P, Q$) at each step.
*   **Attack Injection Model:**
    1.  **False Data Injection (FDI):** Spoofs Bus 5 voltage and active power telemetry, leaving other measurements unchanged.
    2.  **Breaker Manipulation:** Trips the physical breaker of Line 4-5, but spoofs SCADA telemetry to report the breaker as closed ($1.0$).
    3.  **Load Altering:** Injects a massive physical load surge (2.2x) at Bus 8.
*   **HELICS Configuration:** Defines standard federate parameters in [grid_federate.json](file:///d:/Nanna%20PHD project/smartgrid_demo/grid_federate.json) and [network_federate.json](file:///d:/Nanna%20PHD project/smartgrid_demo/network_federate.json) with `strict_input_type_checking = true`. Both federates advance time steps concurrently to prevent deadlock.
*   **Execution Fallback:** If the HELICS broker is not running locally, the script automatically runs in pure software co-simulation mode to ensure 100% stability.

---

### Phase 2: Graph Data Engineering (`graph_data.py`)
Converts raw co-simulation telemetry into graph structures suitable for Graph Neural Networks:
*   **Admittance Matrix ($Y_{bus}$):** Parses MATPOWER Case 9 and calls `makeYbus` to extract the full complex bus admittance matrix $Y_{bus} = G + jB$.
*   **Graph Mapping:** 
    *   **Nodes ($x$):** Represent the 9 buses. Features include normalized voltage magnitude, phase angle, active power, and reactive power.
    *   **Edges (`edge_index`):** Represent the transmission lines (non-zero off-diagonals of $Y_{bus}$).
    *   **Edge Attributes (`edge_attr`):** Include line conductance ($G_{ij}$), susceptance ($B_{ij}$), resistance ($R_{ij}$), and reactance ($X_{ij}$).
*   **Normalization:** Fits and applies a Z-score normalizer to standardise disparate physical telemetry quantities.

---

### Phase 3: Physics-Informed STGNN (`model_stgnn.py`)
Integrates spatial graph representations, temporal recurrences, and physical grid constraints:
*   **GConvGRUCell:** A custom recurrent graph gated recurrent unit. It replaces standard matrix multiplications with graph convolutions ($GCNConv$), capturing spatial grid topology and sequence relationships over a 10-step sliding window.
*   **Dual-Head Outputs:**
    1.  **Classifier Head:** Outputs a logit representing the probability of a cyber-attack.
    2.  **State Estimation Head:** Reconstructs/estimates the true, unnormalized physical grid state ($V, \theta, P, Q$) for all 9 nodes.
*   **AC Power Mismatch Loss ($L_{phy}$):** Formulates differentiable equations in PyTorch to compute the AC active and reactive power flow mismatch at each bus based on Kirchhoff's current and voltage laws:
    $$P_i^{calc} = |V_i| \sum_{j=1}^9 |V_j| (G_{ij}\cos(\theta_i - \theta_j) + B_{ij}\sin(\theta_i - \theta_j))$$
    $$Q_i^{calc} = |V_i| \sum_{j=1}^9 |V_j| (G_{ij}\sin(\theta_i - \theta_j) - B_{ij}\cos(\theta_i - \theta_j))$$
    $$L_{phy} = \frac{1}{9}\sum_{i=1}^9 [ (P_i - P_i^{calc})^2 + (Q_i - Q_i^{calc})^2 ]$$
*   **Total Loss:** Trained using a multi-task loss regularized by physics:
    $$L_{total} = L_{data} + \lambda_{phy} L_{phy}$$
    where $L_{data}$ combines classification BCE and state reconstruction MSE.

---

### Phase 4: Tamper-Evident Cyber Forensics (`forensics.py`)
Protects anomaly alerts from post-intrusion log wiping by adversaries:
*   **RFC 3161 Timestamping:** Generates a SHA-256 hash of the JSON alert file and queries an RFC 3161 Time Stamping Authority (TSA) via HTTP POST. If offline, it generates a local cryptographic signature utilizing a self-signed key.
*   **CVE-2025-52556 Security Patch:** Enforces X.509 signature verification. A custom Python validator extracts the TSA's certificate chain and verifies that the leaf certificate possesses the **Extended Key Usage (EKU) for Time Stamping** (OID `1.3.6.1.5.5.7.3.8`). This blocks signature verification bypass attempts where dummy signatures are appended under unrelated certificates.

---

## 📈 Model Performance
Training the model (`python train_stgnn.py`) over 10 epochs achieves convergence:
*   **Data Loss:** Decreased from `0.8035` to `0.0068`.
*   **Physics Mismatch Loss ($L_{phy}$):** Regularized from `0.0567` to `0.0092`.
*   **Validation Detection Accuracy:** Achieved **100.00%** on shuffled split windows.

---

## 🚀 Execution & Interactive UI

### 1. Training the Model
To retrain the GNN and rebuild the normalizer statistics:
```bash
python train_stgnn.py
```

### 2. Launching the Streamlit UI
To start the interactive web application:
```bash
streamlit run app.py
```

### 3. Interactive Walkthrough Instructions
1.  **Sidebar:** Turn **Inject Anomalies** toggle **ON**.
2.  **Telemetry Charts:** Observe the **Physics Residual Chart** (orange line). During normal states (step 0-400), it sits at zero. During the FDI attack (step 400-600) and breaker trip (step 1000-1200), the residual **spikes up**, proving that the data violates Kirchhoff's grid constraints.
3.  **Topology Map:** Use the slider to select **Step 1050**. On the topology map, the line between Bus 4 and Bus 5 will draw as a **red dashed line**, indicating that the breaker has tripped physically (despite SCADA reports trying to hide it).
4.  **State Estimation Table:** At **Step 450** (during FDI), observe how the GNN reconstructs the true voltage of Bus 5, filtering out the hacker's spoofed readings.
5.  **Forensics Logging:** Select an alert step from the dropdown. Review the hash digest and TSA certificate validation.
6.  **Tampering Demo:** Click **"Simulate Log Tampering Attempt"**. The JSON file is modified, and the console immediately flags a **❌ Integrity Verification: FAILED (TAMPERING DETECTED!)** alert, demonstrating protection against log alteration.
