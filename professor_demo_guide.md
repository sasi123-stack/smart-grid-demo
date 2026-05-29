# 🎓 Smart Grid Threat Intelligence: Professor Demo Guide

This guide is designed to help you confidently present the deployed application to your professor. It maps directly to your PhD synopsis and proves your core hypothesis.

## 🔗 The Demo Link
**Open this link to show the live application:**
[https://huggingface.co/spaces/sasidhara123/smartgrid-demo](https://huggingface.co/spaces/sasidhara123/smartgrid-demo)

*(You can also run it locally via `streamlit run app.py`)*

---

## 🗣️ Step-by-Step Presentation Script

### Step 1: Introduction & Hypothesis
**What to say:**
> "Professor, my PhD synopsis proposes that traditional IT cybersecurity isn't enough for smart grids. My hypothesis is that **physics-informed anomaly detection improves cyber-attack detection accuracy and reduces false positives.** I have built a fully working software prototype to demonstrate this."

### Step 2: Explaining the Data Generation (RO2)
**Action:** Point to the **"Simulation Samples"** slider on the left sidebar.
**What to say:**
> "First, the system simulates real-time smart grid telemetry (Voltage, Frequency, Power Flow, and Breaker Status). To test the system, I injected three specific types of cyber-physical attacks:
> 1. **False Data Injection (FDI)**
> 2. **Breaker Manipulation**
> 3. **Load Altering Attacks**
> You can dynamically adjust the number of samples using this slider, and the dataset is generated on the fly."

### Step 3: The Physics-Informed Approach (RO1)
**Action:** Scroll down to the **"Voltage Monitoring"** and **"Physics Residual"** charts.
**What to say:**
> "The core of my approach is the **Physics Residual**. Instead of just looking for statistical outliers, the software calculates the physical consistency between power flow and voltage based on electrical laws ($P = VI$). If a hacker spoofs the power flow data without changing the physical voltage accordingly, the residual spikes. You can clearly see these spikes in the 'Physics Residual' chart exactly when the attacks occur."

### Step 4: Machine Learning & Detection (RO3)
**Action:** Show the **Top Metrics** (Dataset Size, Model Accuracy, Detected Attacks) and the **"Anomaly Score"** chart.
**What to say:**
> "I trained a Random Forest classifier that takes both the raw telemetry *and* the physics residual as features. As you can see, the model achieves a very high accuracy. The 'Anomaly Score' chart shows exactly how confident the AI is that an attack is occurring at any given timestamp."

### Step 5: Conclusion & Proof
**Action:** Show the **"Research Hypothesis Validation"** and the raw classification report at the bottom.
**What to say:**
> "By combining standard machine learning with physics-based constraints, the model perfectly isolates the attacks with minimal false positives. This working software successfully proves the hypothesis outlined in my synopsis."

---

## 🛠️ How the Code Works (If the professor asks)
If the professor wants to see the code, explain the three main files:
1. `simulator.py`: Contains the logic for generating the grid data and mathematically injecting the cyber-attacks.
2. `model.py`: Contains the `PhysicsInformedDetector` which trains the AI model using both data features and physics equations.
3. `app.py`: The Streamlit dashboard that ties it all together into an interactive UI.
