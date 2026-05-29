import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool

class GConvGRUCell(nn.Module):
    """
    Graph Convolutional Gated Recurrent Unit (GConvGRU) cell.
    Captures both spatial relationships in graph topology and temporal dynamics.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super(GConvGRUCell, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Gates: Update gate (z), Reset gate (r), and Candidate state (h_tilde)
        self.conv_x_z = GCNConv(in_channels, out_channels)
        self.conv_h_z = GCNConv(out_channels, out_channels)
        
        self.conv_x_r = GCNConv(in_channels, out_channels)
        self.conv_h_r = GCNConv(out_channels, out_channels)
        
        self.conv_x_h = GCNConv(in_channels, out_channels)
        self.conv_h_h = GCNConv(out_channels, out_channels)

    def forward(self, x, edge_index, edge_weight=None, h=None):
        if h is None:
            h = torch.zeros(x.size(0), self.out_channels, device=x.device)
            
        z = torch.sigmoid(self.conv_x_z(x, edge_index, edge_weight) + self.conv_h_z(h, edge_index, edge_weight))
        r = torch.sigmoid(self.conv_x_r(x, edge_index, edge_weight) + self.conv_h_r(h, edge_index, edge_weight))
        
        # Candidate hidden state uses r to gate the previous hidden state
        h_tilde = torch.tanh(self.conv_x_h(x, edge_index, edge_weight) + self.conv_h_h(r * h, edge_index, edge_weight))
        
        h_next = z * h + (1 - z) * h_tilde
        return h_next

class PI_STGNN(nn.Module):
    """
    Physics-Informed Spatio-Temporal Graph Neural Network (PI-STGNN).
    Combines spatio-temporal sequence representations and a state estimation block.
    """
    def __init__(self, in_channels=4, hidden_channels=16, num_nodes=9):
        super(PI_STGNN, self).__init__()
        self.hidden_channels = hidden_channels
        self.num_nodes = num_nodes
        
        # Temporal graph convolution recurrent cell
        self.gconv_gru = GConvGRUCell(in_channels, hidden_channels)
        
        # State estimation head (reconstructs physical: [V, theta, P, Q] per node)
        self.state_head = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )
        
        # Anomaly classifier head (binary score for sequence classification)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, batched_seq):
        # batched_seq: list of W PyG Batch objects
        device = batched_seq[0].x.device
        total_nodes = batched_seq[0].x.size(0)
        
        h = torch.zeros(total_nodes, self.hidden_channels, device=device)
        
        # Recurrent graph convolution loop across the sliding window
        for batch_t in batched_seq:
            h = self.gconv_gru(batch_t.x, batch_t.edge_index, h=h)
            
        # h: [B * 9, hidden_channels]
        # Predict the physical states (V, theta, P, Q) for all nodes
        state_pred = self.state_head(h) # shape [B * 9, 4]
        
        # Aggregate node hidden states for each grid instance in the batch
        g_pooled = global_mean_pool(h, batched_seq[-1].batch) # shape [B, hidden_channels]
        
        # Compute binary anomaly logits
        logits = self.classifier(g_pooled).squeeze(-1) # shape [B]
        
        return logits, state_pred

def ac_power_mismatch_loss(V, theta, P, Q, G, B):
    """
    Calculates the AC power flow mismatch at each node.
    V, theta, P, Q shape: [B, 9]
    G, B shape: [9, 9] (Real and Imaginary parts of Ybus admittance matrix)
    
    Penalizes deviations from Kirchhoff's Current and Voltage laws.
    """
    # V, theta, P, Q are [B, 9] tensors
    # Expand to compute differences: V_i, V_j, theta_i, theta_j
    V_i = V.unsqueeze(2) # [B, 9, 1]
    V_j = V.unsqueeze(1) # [B, 1, 9]
    
    theta_i = theta.unsqueeze(2) # [B, 9, 1]
    theta_j = theta.unsqueeze(1) # [B, 1, 9]
    
    theta_diff = theta_i - theta_j # [B, 9, 9]
    
    cos_diff = torch.cos(theta_diff)
    sin_diff = torch.sin(theta_diff)
    
    # Expand admittance matrices
    G_expanded = G.unsqueeze(0) # [1, 9, 9]
    B_expanded = B.unsqueeze(0) # [1, 9, 9]
    
    # P_calc_i = V_i * sum_j ( V_j * (G_ij * cos(theta_ij) + B_ij * sin(theta_ij)) )
    term_P = G_expanded * cos_diff + B_expanded * sin_diff # [B, 9, 9]
    P_calc = V * torch.sum(V_j * term_P, dim=2) # [B, 9]
    
    # Q_calc_i = V_i * sum_j ( V_j * (G_ij * sin(theta_ij) - B_ij * cos(theta_ij)) )
    term_Q = G_expanded * sin_diff - B_expanded * cos_diff # [B, 9, 9]
    Q_calc = V * torch.sum(V_j * term_Q, dim=2) # [B, 9]
    
    # Compute active & reactive power mismatches
    mismatch_P = P - P_calc
    mismatch_Q = Q - Q_calc
    
    # Physics Loss is the MSE of mismatches
    loss_P = torch.mean(mismatch_P ** 2)
    loss_Q = torch.mean(mismatch_Q ** 2)
    
    return loss_P + loss_Q

def compute_total_loss(logits, labels, state_pred, state_target, G, B, lambda_phy=0.5):
    """
    Loss = L_data + lambda * L_phy
    where L_data includes BCELoss and state reconstruction MSE,
    and L_phy enforces physical AC power flow constraints.
    """
    # Ensure labels match logits shape
    labels = labels.view_as(logits)
    # 1. Data Loss: Binary classification BCE + physical state reconstruction MSE
    bce_criterion = nn.BCEWithLogitsLoss()
    loss_class = bce_criterion(logits, labels)
    
    mse_criterion = nn.MSELoss()
    loss_recon = mse_criterion(state_pred, state_target)
    
    loss_data = loss_class + loss_recon
    
    # 2. Physics-Informed Loss
    # Reshape predictions to [B, 9, 4] to match AC calculations
    batch_size = logits.size(0) if logits.dim() > 0 else 1
    state_pred_reshaped = state_pred.view(batch_size, 9, 4)
    
    V_pred = state_pred_reshaped[:, :, 0]
    theta_pred = state_pred_reshaped[:, :, 1]
    P_pred = state_pred_reshaped[:, :, 2]
    Q_pred = state_pred_reshaped[:, :, 3]
    
    loss_phy = ac_power_mismatch_loss(V_pred, theta_pred, P_pred, Q_pred, G, B)
    
    # Total loss
    loss_total = loss_data + lambda_phy * loss_phy
    
    return loss_total, loss_class.item(), loss_recon.item(), loss_phy.item()

if __name__ == "__main__":
    print("[RUNNING] Testing model architecture...")
    model = PI_STGNN()
    print("[SUCCESS] Model initialized successfully.")
    
    # Mock data test
    from torch_geometric.data import Data, Batch
    x = torch.randn(9, 4)
    edge_index = torch.tensor([[0,1,1,2],[1,0,2,1]], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)
    batch = Batch.from_data_list([data])
    
    logits, state_pred = model([batch])
    print("Output logits shape:", logits.shape)
    print("Output state_pred shape:", state_pred.shape)
