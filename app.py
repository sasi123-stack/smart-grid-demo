import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
import torch
import json
import joblib
from datetime import datetime

# Import local modules
from co_simulation import run_co_simulation
from graph_data import GraphDataEngineer
from model_stgnn import PI_STGNN, ac_power_mismatch_loss
from forensics import ForensicsLogger, verify_alert_anchor

# Page Configuration
st.set_page_config(
    page_title="APTI: Autonomous Predictive Threat Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection (Glassmorphism, Dark Accents, Clean layout)
st.markdown("""
<style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(15px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes titleGlow {
        0% { text-shadow: 0 0 10px rgba(0, 198, 255, 0.1); }
        50% { text-shadow: 0 0 20px rgba(0, 198, 255, 0.4), 0 0 30px rgba(0, 114, 255, 0.2); }
        100% { text-shadow: 0 0 10px rgba(0, 198, 255, 0.1); }
    }
    @keyframes pulseRedBorder {
        0% { border-color: rgba(231, 76, 60, 0.4); box-shadow: 0 0 0 0 rgba(231, 76, 60, 0.2); }
        50% { border-color: rgba(231, 76, 60, 1.0); box-shadow: 0 0 12px 4px rgba(231, 76, 60, 0.3); }
        100% { border-color: rgba(231, 76, 60, 0.4); box-shadow: 0 0 0 0 rgba(231, 76, 60, 0); }
    }
    .main-title {
        font-size: 38px;
        font-weight: 800;
        background: linear-gradient(135deg, #00C6FF, #0072FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
        text-align: center;
        animation: titleGlow 4s infinite ease-in-out;
    }
    .subtitle {
        font-size: 16px;
        color: #7F8C8D;
        text-align: center;
        margin-bottom: 40px;
        animation: fadeIn 1s ease-out;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        animation: fadeIn 0.8s ease-out;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    .metric-card:hover {
        transform: translateY(-4px) scale(1.02);
        border-color: rgba(0, 198, 255, 0.4);
        box-shadow: 0 8px 16px rgba(0, 198, 255, 0.15);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #00C6FF;
    }
    .metric-label {
        font-size: 12px;
        color: #BDC3C7;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .status-secure {
        color: #2ECC71;
        font-weight: bold;
    }
    .status-alert {
        color: #E74C3C;
        font-weight: bold;
        animation: pulseRedBorder 2s infinite ease-in-out;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>Autonomous Predictive Threat Intelligence (APTI)</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Physics-Informed Spatio-Temporal GNN Cyber-Physical Smart Grid Anomaly Detection System</div>", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.header("🛡️ Simulation Settings")

simulation_samples = st.sidebar.slider("Time Steps to Generate", 200, 1500, 600, step=100)
lambda_phy = st.sidebar.slider("Physics Loss Weight (λ_phy)", 0.0, 1.0, 0.5, step=0.1)

# Animation Player controls
st.sidebar.markdown("---")
st.sidebar.subheader("🎥 Live Simulation Player")
play_sim = st.sidebar.toggle("Auto-Play Telemetry Stream", value=False)
play_speed = st.sidebar.slider("Stream Speed (sec/step)", 0.1, 1.5, 0.4, step=0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Live Attack Injection")
inject_attacks = st.sidebar.toggle("Inject Anomalies in Telemetry", value=True)

if inject_attacks:
    st.sidebar.info(
        "🚨 **Attack Schedule:**\n"
        "- **0% - 30% Time:** Normal Operation\n"
        "- **33% - 50% Time:** FDI Attack (Bus 5 Voltage spoofed)\n"
        "- **50% - 83% Time:** Breaker Manipulation (Line 4-5 physical trip, telemetry spoofed closed)\n"
        "- **83% - 100% Time:** Load Altering Attack (Bus 8 load 2.2x increase)"
    )
else:
    st.sidebar.success("✅ Clean Co-simulation (No attacks injected)")

st.sidebar.markdown("---")
st.sidebar.markdown("**APTI Framework Core Components:**")
st.sidebar.caption("1. HELICS Co-Simulation Broker")
st.sidebar.caption("2. PYPOWER Admittance Parser")
st.sidebar.caption("3. Spatio-Temporal Graph GRU Model")
st.sidebar.caption("4. RFC 3161 Tamper-Evident Logs")

# ----------------- LOAD ARTIFACTS -----------------
@st.cache_resource
def load_trained_model():
    """Loads the pre-trained STGNN model and the Graph Engineer normalizer."""
    if os.path.exists("stgnn_model.pth") and os.path.exists("graph_engineer.pkl"):
        try:
            # Load Graph Engineer
            engineer = joblib.load("graph_engineer.pkl")
            
            # Load Model
            model = PI_STGNN()
            model.load_state_dict(torch.load("stgnn_model.pth", map_location=torch.device('cpu')))
            model.eval()
            return model, engineer, True
        except Exception as e:
            return None, None, f"Error loading model: {e}"
    else:
        return None, None, False

model, engineer, model_loaded = load_trained_model()

# If model not trained, show button
if model_loaded is not True:
    st.warning("⚠️ Pre-trained GNN model weights or normalizer stats not found. Please run training pipeline first.")
    if st.button("🚀 Train PI-STGNN Model Now"):
        with st.spinner("Generating co-simulation graphs and training model (10 epochs)..."):
            from train_stgnn import train_pipeline
            train_pipeline(epochs=10, batch_size=32, lambda_phy=lambda_phy)
            st.cache_data.clear() # Clear all caches to load the new model and rerun with new weights
            st.rerun()
    st.stop()

# Simple custom batch container to bypass PyG's heavy Batch.from_data_list overhead in loops
class SimpleBatch:
    def __init__(self, x, edge_index, batch):
        self.x = x
        self.edge_index = edge_index
        self.batch = batch

@st.cache_data
def get_simulation_and_inference_results(samples, inject_attacks):
    """Runs co-simulation and STGNN inference, caching the results to keep UI responsive."""
    raw_data = run_co_simulation(samples=samples, inject_attacks=inject_attacks)
    
    # Create window sequences for GNN prediction
    windows = engineer.build_sliding_windows(raw_data, window_size=10)
    
    predictions = []
    anomaly_scores = []
    predicted_states = []
    
    with torch.no_grad():
        # Process each sliding window sequence
        for i in range(len(windows)):
            window_seq, label = windows[i]
            
            # Batch of 1 sequence using ultra-fast SimpleBatch
            batched_seq = []
            for t in range(len(window_seq)):
                g = window_seq[t]
                batch_t = SimpleBatch(
                    x=g.x,
                    edge_index=g.edge_index,
                    batch=torch.zeros(g.x.size(0), dtype=torch.long, device=g.x.device)
                )
                batched_seq.append(batch_t)
                
            logits, state_pred = model(batched_seq)
            
            score = torch.sigmoid(logits).item()
            pred = 1.0 if score > 0.5 else 0.0
            
            anomaly_scores.append(score)
            predictions.append(pred)
            
            # Predicted physical state at the last step: shape [9, 4]
            predicted_states.append(state_pred.numpy())
            
    # Pad predictions for the first window_size - 1 steps (fill with 0)
    pad_len = 10 - 1
    padded_predictions = [0.0] * pad_len + predictions
    padded_scores = [0.0] * pad_len + anomaly_scores
    
    # Calculate Physics Residuals (reported vs calculations)
    G = torch.tensor(engineer.Ybus.real.toarray(), dtype=torch.float)
    B = torch.tensor(engineer.Ybus.imag.toarray(), dtype=torch.float)
    
    mismatches = []
    for t in range(len(raw_data)):
        V = torch.tensor([raw_data[t]["voltages"]], dtype=torch.float)
        theta = torch.tensor([raw_data[t]["angles"]], dtype=torch.float)
        P = torch.tensor([raw_data[t]["active_powers"]], dtype=torch.float)
        Q = torch.tensor([raw_data[t]["reactive_powers"]], dtype=torch.float)
        
        loss_mismatch = ac_power_mismatch_loss(V, theta, P, Q, G, B)
        mismatches.append(loss_mismatch.item())
        
    return raw_data, padded_predictions, padded_scores, predicted_states, mismatches

# ----------------- RUN CO-SIMULATION & INFERENCE -----------------
with st.spinner("Executing federated co-simulation and running GNN threat analysis..."):
    raw_data, padded_predictions, padded_scores, predicted_states, mismatches = get_simulation_and_inference_results(
        simulation_samples, inject_attacks
    )
    df = pd.DataFrame(raw_data)

pad_len = 10 - 1
df["predicted_attack"] = padded_predictions
df["anomaly_score"] = padded_scores
df["physics_residual"] = mismatches

# ----------------- DASHBOARD SECTIONS -----------------

# Layout columns for top metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"<div class='metric-card'>"
        f"<div class='metric-value'>{len(df)}</div>"
        f"<div class='metric-label'>Telemetry Samples</div>"
        f"</div>",
        unsafe_allow_html=True
    )
with col2:
    actual_attacks = int(df["attack"].sum())
    st.markdown(
        f"<div class='metric-card'>"
        f"<div class='metric-value' style='color:#E74C3C;'>{actual_attacks}</div>"
        f"<div class='metric-label'>Actual Attack Steps</div>"
        f"</div>",
        unsafe_allow_html=True
    )
with col3:
    detected_attacks = int(df["predicted_attack"].sum())
    st.markdown(
        f"<div class='metric-card'>"
        f"<div class='metric-value' style='color:#2ECC71;'>{detected_attacks}</div>"
        f"<div class='metric-label'>GNN Detected Attacks</div>"
        f"</div>",
        unsafe_allow_html=True
    )
with col4:
    # Compute accuracy
    correct = (df["predicted_attack"] == df["attack"]).sum()
    accuracy = correct / len(df)
    st.markdown(
        f"<div class='metric-card'>"
        f"<div class='metric-value'>{accuracy:.2%}</div>"
        f"<div class='metric-label'>Model Detection Accuracy</div>"
        f"</div>",
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

# Main Grid layout: 2 columns
col_left, col_right = st.columns([2, 3])

with col_left:
    st.subheader("⚡ 9-Bus Electrical Topology Map")
    
    # Selection slider for step
    # Session State for Live Simulation Player
    if "current_step_val" not in st.session_state:
        st.session_state.current_step_val = len(df) // 2
        
    # Bound current step in case dataset size changed
    if st.session_state.current_step_val >= len(df):
        st.session_state.current_step_val = len(df) - 1
    if st.session_state.current_step_val < 0:
        st.session_state.current_step_val = 0

    # Selection slider for step connected to session state for live animation
    step = st.slider(
        "Select Time Step to View Topology", 
        0, len(df)-1, 
        value=st.session_state.current_step_val,
        key="step_slider"
    )
    st.session_state.current_step_val = step
    step_data = raw_data[step]
    
    # NetworkX plot
    G_nx = nx.Graph()
    # Case 9 connections
    edges = [
        (4, 1), (4, 5), (5, 6), (3, 6), (6, 7), (7, 8), (8, 2), (8, 9), (9, 4)
    ]
    G_nx.add_edges_from(edges)
    
    # Coordinates layout
    pos = {
        1: (-2.0, 2.0),  # Gen 1 (Swing)
        4: (-2.0, 1.0),  # Bus 4
        9: (-1.0, 0.0),  # Bus 9
        8: (0.0, -1.0),  # Bus 8
        2: (0.0, -2.0),  # Gen 2
        7: (1.0, 0.0),   # Bus 7
        6: (2.0, 1.0),   # Bus 6
        3: (2.0, 2.0),   # Gen 3
        5: (0.0, 1.5)    # Bus 5
    }
    
    # Determine colors
    node_colors = []
    for n in G_nx.nodes():
        if n in [1, 2, 3]:
            node_colors.append('#00C6FF') # Generator
        elif n in [5, 6, 8]:
            node_colors.append('#E74C3C') # Load
        else:
            node_colors.append('#95A5A6') # Transmission
            
    # Check if a branch is physically tripped at this step
    edge_colors = []
    edge_styles = []
    for u, v in G_nx.edges():
        # Line 4-5 is branch index 1
        is_tripped = False
        if step_data["physical_breakers"][1] == 0: # Line 4-5 tripped
            if (u == 4 and v == 5) or (u == 5 and v == 4):
                is_tripped = True
                
        if is_tripped:
            edge_colors.append('#E74C3C') # Red
            edge_styles.append('dashed')
        else:
            edge_colors.append('#2C3E50')
            edge_styles.append('solid')
            
    fig, ax = plt.subplots(figsize=(6, 5))
    nx.draw_networkx_nodes(G_nx, pos, node_color=node_colors, node_size=600, ax=ax)
    
    for i, edge in enumerate(G_nx.edges()):
        nx.draw_networkx_edges(
            G_nx, pos, edgelist=[edge], edge_color=edge_colors[i],
            style=edge_styles[i], width=2.5, ax=ax
        )
        
    nx.draw_networkx_labels(G_nx, pos, font_color='white', font_weight='bold', font_size=10, ax=ax)
    ax.axis('off')
    st.pyplot(fig)
    
    # Show active parameters at selected step
    st.markdown(f"**Selected Time Step:** `{step}` | **Attack State:** `{step_data['attack_type']}`")
    
    # State Estimation table (Predicted vs Reported)
    st.markdown("**🔍 Spatio-Temporal GNN State Reconstitution (Bus 5):**")
    if step >= pad_len:
        pred_idx = step - pad_len
        # Get reconstructed values for Bus 5 (index 4)
        rep_v = step_data["voltages"][4]
        rep_p = step_data["active_powers"][4]
        
        est_v = predicted_states[pred_idx][4, 0]
        est_p = predicted_states[pred_idx][4, 2]
        
        est_df = pd.DataFrame({
            "Metric": ["Voltage Magnitude (p.u.)", "Active Power (p.u.)"],
            "Reported Telemetry": [f"{rep_v:.4f}", f"{rep_p:.4f}"],
            "PI-STGNN Estimation": [f"{est_v:.4f}", f"{est_p:.4f}"],
            "Delta (Residual)": [f"{abs(rep_v-est_v):.4f}", f"{abs(rep_p-est_p):.4f}"]
        })
        st.table(est_df)
    else:
        st.info("State Estimation unavailable during the first 10 window startup steps.")

with col_right:
    st.subheader("📈 Real-time Telemetry & Threat Metrics")
    
    # Chart 1: Voltages
    fig_v, ax_v = plt.subplots(figsize=(9, 2.3))
    for node in range(9):
        # Extract voltages for this node across time
        v_node = [raw_data[t]["voltages"][node] for t in range(len(raw_data))]
        ax_v.plot(df["time"], v_node, label=f"Bus {node+1}", alpha=0.7)
    ax_v.set_ylabel("Voltage (p.u.)")
    ax_v.axvspan(400, 600, color='red', alpha=0.15, label="FDI Attack Window" if inject_attacks else None)
    ax_v.axvspan(1000, 1200, color='orange', alpha=0.15, label="Breaker Manipulation" if inject_attacks else None)
    ax_v.grid(True, linestyle="--", alpha=0.5)
    st.pyplot(fig_v)
    
    # Chart 2: Physics Mismatch Residual
    fig_r, ax_r = plt.subplots(figsize=(9, 2.3))
    ax_r.plot(df["time"], df["physics_residual"], color='#E67E22', linewidth=2, label="KCL/KVL Mismatch")
    ax_r.set_ylabel("Physics Residual")
    ax_r.axvspan(400, 600, color='red', alpha=0.15)
    ax_r.axvspan(1000, 1200, color='orange', alpha=0.15)
    ax_r.grid(True, linestyle="--", alpha=0.5)
    ax_r.legend()
    st.pyplot(fig_r)
    
    # Chart 3: Anomaly Score & Detection
    fig_s, ax_s = plt.subplots(figsize=(9, 2.3))
    ax_s.plot(df["time"], df["anomaly_score"], color='#9B59B6', linewidth=2.5, label="GNN Anomaly Score")
    ax_s.set_ylabel("Detection Score")
    ax_s.set_xlabel("Time Step")
    ax_s.axhline(0.5, color='red', linestyle="--", alpha=0.7, label="Threshold (0.5)")
    ax_s.grid(True, linestyle="--", alpha=0.5)
    ax_s.legend()
    st.pyplot(fig_s)

st.markdown("---")

# ----------------- FORENSICS CONSOLE -----------------
st.subheader("📑 Tamper-Evident Cyber Forensics Console (RFC 3161)")

forensics_logger = ForensicsLogger()

# Alert generation triggers
alerts_df = df[df["predicted_attack"] == 1.0]

if len(alerts_df) > 0:
    st.write(f"Detected **{len(alerts_df)}** critical anomalies. Below are the forensics alert logs anchored to the blockchain/TSA:")
    
    # Select alert to inspect
    alert_steps = alerts_df["time"].tolist()
    selected_alert_step = st.selectbox("Select Alert Timestamp to Verify Integrity", alert_steps)
    
    alert_row = df[df["time"] == selected_alert_step].iloc[0]
    
    # Generate/Anchor the alert on disk if not already done
    alert_info = forensics_logger.anchor_alert(
        timestamp=datetime.now().strftime("%Y-%m-%dT%H:%M:%S") + f" (Step {selected_alert_step})",
        alert_type=alert_row["attack_type"],
        description=f"Grid anomaly detected at step {selected_alert_step} by PI-STGNN. Physics mismatch: {alert_row['physics_residual']:.6f}",
        node_states={
            "voltages": alert_row["voltages"],
            "active_powers": alert_row["active_powers"]
        }
    )
    
    # Verification GUI
    col_verify1, col_verify2 = st.columns([3, 2])
    
    with col_verify1:
        st.markdown("#### Alert Metadata & Cryptographic Anchor")
        st.json({
            "Log File Path": alert_info["log_file"],
            "Timestamp Token Path": alert_info["tsr_file"],
            "SHA-256 Digest": alert_info["hash"],
            "Orchestrator Mode": "RFC 3161 TSA (Online)" if alert_info["is_online"] else "Local PKCS7 Cryptographic Signature (Offline)"
        })
        
    with col_verify2:
        st.markdown("#### Cryptographic Purpose & Signature Verification")
        
        # Run verify
        is_valid, msg = verify_alert_anchor(alert_info["log_file"], alert_info["tsr_file"], forensics_logger)
        
        if is_valid:
            st.success(f"🛡️ **Integrity Verification: SUCCESS**\n\n{msg}")
            
            # Show Security Patch Details
            st.markdown(
                "##### 🔒 CVE-2025-52556 Vulnerability Status:\n"
                "- **Vulnerability Description:** Improper verification of cryptographic signatures allows attackers to bypass TSA validation by appending dummy signatures under valid CA certificates.\n"
                "- **Mitigation Applied:** Strictly checking certificate Extended Key Usage (`1.3.6.1.5.5.7.3.8` OID) to enforce `TIMESTAMP_SIGN` purpose constraints on the X.509 verification context.\n"
                "- **Status:** **BLOCKED & SECURED** (Custom Python EKU validator active)."
            )
        else:
            st.error(f"❌ **Integrity Verification: FAILED**\n\nReason: {msg}")
            
        # Add Tampering Simulation Button
        if st.button("😈 Simulate Log Tampering Attempt"):
            # Alter the JSON log file
            with open(alert_info["log_file"], "r") as f:
                tampered_json = json.load(f)
            # Alter the description slightly
            tampered_json["description"] = "No anomaly detected, logs cleared."
            with open(alert_info["log_file"], "w") as f:
                json.dump(tampered_json, f)
                
            st.warning("⚠️ Log file has been altered! Retrying verification...")
            
            is_valid_t, msg_t = verify_alert_anchor(alert_info["log_file"], alert_info["tsr_file"], forensics_logger)
            if not is_valid_t:
                st.error(f"🚨 **Defense Active: TAMPERING DETECTED!**\n\n{msg_t}")
            else:
                st.success("Verification passed (this shouldn't happen!).")
else:
    st.info("No anomalies detected in this simulation run. Try enabling attack injections on the sidebar.")

# If Auto-Play is active, sleep and advance the step, then rerun
if play_sim:
    import time
    time.sleep(play_speed)
    st.session_state.current_step_val = (st.session_state.current_step_val + 1) % len(df)
    st.rerun()
