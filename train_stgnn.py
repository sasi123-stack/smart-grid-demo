import numpy as np
# Runtime monkeypatch for NumPy 2.x and PYPOWER compatibility
if not hasattr(np, 'in1d'):
    np.in1d = np.isin

import os
import torch
import joblib
from co_simulation import run_co_simulation
from graph_data import GraphDataEngineer
from model_stgnn import PI_STGNN, compute_total_loss
from torch_geometric.data import Batch

def get_batches(windows_list, batch_size=32):
    """Collates list of windows into batched sequences of graphs for training."""
    batches = []
    for i in range(0, len(windows_list), batch_size):
        batch_slice = windows_list[i:i+batch_size]
        if len(batch_slice) == 0:
            continue
            
        window_size = len(batch_slice[0][0])
        labels = torch.stack([b[1] for b in batch_slice])
        
        # Build state targets: [B * 9, 4] containing raw [V, theta, P, Q] at the last step
        state_targets = []
        for sample in batch_slice:
            last_graph = sample[0][-1]
            v = last_graph.v_raw
            a = last_graph.a_raw
            p = last_graph.p_raw
            q = last_graph.q_raw
            state_targets.append(torch.stack([v, a, p, q], dim=1))
            
        state_targets = torch.cat(state_targets, dim=0)
        
        # Build batched sequence graphs
        batched_seq = []
        for t in range(window_size):
            graphs_t = [sample[0][t] for sample in batch_slice]
            batch_t = Batch.from_data_list(graphs_t)
            batched_seq.append(batch_t)
            
        batches.append((batched_seq, labels, state_targets))
    return batches

def train_pipeline(epochs=10, batch_size=32, lambda_phy=0.5):
    print("=" * 60)
    print("=== APTI Spatio-Temporal GNN Training Pipeline ===")
    print("=" * 60)
    
    # 1. Generate co-simulation data (1200 samples)
    print("[1/5] Running cyber-physical co-simulation...")
    raw_telemetry = run_co_simulation(samples=1200)
    
    # 2. Extract topology and build graphs
    print("[2/5] Engineering graph structures & extracting admittance...")
    engineer = GraphDataEngineer()
    windows = engineer.build_sliding_windows(raw_telemetry, window_size=10)
    
    # Admittance tensors for physics constraints
    G = torch.tensor(engineer.Ybus.real.toarray(), dtype=torch.float)
    B = torch.tensor(engineer.Ybus.imag.toarray(), dtype=torch.float)
    
    # Shuffle windows to distribute all attack types across splits
    import random
    random.seed(42)
    random.shuffle(windows)
    
    # Split into train/validation (80/20)
    split = int(len(windows) * 0.8)
    train_windows = windows[:split]
    val_windows = windows[split:]
    
    print(f"      Total windows: {len(windows)}")
    print(f"      Train windows: {len(train_windows)}")
    print(f"      Val windows:   {len(val_windows)}")
    
    # Batch data
    train_batches = get_batches(train_windows, batch_size=batch_size)
    val_batches = get_batches(val_windows, batch_size=batch_size)
    
    # 3. Instantiate model
    print("[3/5] Initializing PI-STGNN model architecture...")
    model = PI_STGNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    # 4. Training loop
    print("[4/5] Starting physics-informed training loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_class_loss = 0.0
        total_recon_loss = 0.0
        total_phy_loss = 0.0
        
        for seq, labels, targets in train_batches:
            optimizer.zero_grad()
            logits, state_pred = model(seq)
            
            loss, l_c, l_r, l_p = compute_total_loss(
                logits, labels, state_pred, targets, G, B, lambda_phy=lambda_phy
            )
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_class_loss += l_c
            total_recon_loss += l_r
            total_phy_loss += l_p
            
        # Validation
        model.eval()
        val_loss = 0.0
        correct_preds = 0
        total_preds = 0
        
        with torch.no_grad():
            for seq, labels, targets in val_batches:
                logits, state_pred = model(seq)
                loss, _, _, _ = compute_total_loss(
                    logits, labels, state_pred, targets, G, B, lambda_phy=lambda_phy
                )
                val_loss += loss.item()
                
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct_preds += (preds == labels.view_as(preds)).sum().item()
                total_preds += labels.size(0)
                
        num_train = len(train_batches)
        num_val = len(val_batches)
        val_acc = (correct_preds / total_preds) if total_preds > 0 else 0.0
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
              f"Train Loss: {total_loss/num_train:.4f} [Class: {total_class_loss/num_train:.4f}, "
              f"Recon: {total_recon_loss/num_train:.4f}, Phys: {total_phy_loss/num_train:.4f}] | "
              f"Val Loss: {val_loss/num_val:.4f} | Val Acc: {val_acc:.2%}")
              
    # 5. Save artifacts
    print("[5/5] Saving model weights and normalizer states...")
    torch.save(model.state_dict(), "stgnn_model.pth")
    
    # Save the graph engineer (which contains the fitted normalizer stats & admittance details)
    joblib.dump(engineer, "graph_engineer.pkl")
    print("[SUCCESS] Training pipeline completed. Saved 'stgnn_model.pth' and 'graph_engineer.pkl'.")

if __name__ == "__main__":
    train_pipeline(epochs=10, batch_size=32, lambda_phy=0.5)
