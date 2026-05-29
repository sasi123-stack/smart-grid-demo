import numpy as np
# Runtime monkeypatch for NumPy 2.x and PYPOWER compatibility
if not hasattr(np, 'in1d'):
    np.in1d = np.isin

import torch
from torch_geometric.data import Data
from pypower.api import case9, ext2int, makeYbus

class GraphDataEngineer:
    def __init__(self):
        # 1. Admittance Matrix Extraction
        # Load standard Case 9
        self.mpc = ext2int(case9())
        
        # Calculate Ybus (9x9 complex sparse matrix)
        self.Ybus, _, _ = makeYbus(self.mpc['baseMVA'], self.mpc['bus'], self.mpc['branch'])
        self.Ybus_coo = self.Ybus.tocoo()
        
        # Identify non-zero off-diagonal elements for edge connections
        # This represents physical lines connecting the buses
        row = self.Ybus_coo.row
        col = self.Ybus_coo.col
        data = self.Ybus_coo.data
        
        mask = row != col
        self.edge_row = row[mask]
        self.edge_col = col[mask]
        self.edge_val = data[mask]
        
        # Create PyG edge_index tensor
        self.edge_index = torch.tensor(np.vstack([self.edge_row, self.edge_col]), dtype=torch.long)
        
        # Build physical branch attributes (edge_attr)
        # We will extract resistance (R), reactance (X) and admittance (G, B) for each branch
        edge_attrs = []
        for i in range(len(self.edge_row)):
            r_bus = self.edge_row[i]
            c_bus = self.edge_col[i]
            
            # Find the branch in mpc['branch'] connecting r_bus and c_bus
            # In mpc['branch'], columns 0 and 1 are 0-indexed bus numbers after ext2int
            f_bus = r_bus
            t_bus = c_bus
            
            # Search branch list
            branch_match = None
            for b in range(self.mpc['branch'].shape[0]):
                b_from = int(self.mpc['branch'][b, 0])
                b_to = int(self.mpc['branch'][b, 1])
                if (b_from == f_bus and b_to == t_bus) or (b_from == t_bus and b_to == f_bus):
                    branch_match = self.mpc['branch'][b]
                    break
            
            # Extract R, X
            if branch_match is not None:
                R = branch_match[2] # BR_R
                X = branch_match[3] # BR_X
            else:
                R = 0.0
                X = 0.1 # fallback
                
            # Admittance G and B (real and imaginary parts of Y_ij)
            G = self.edge_val[i].real
            B = self.edge_val[i].imag
            
            edge_attrs.append([G, B, R, X])
            
        self.edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        
        # Scaling stats (mean, std) for Z-score normalization of node features
        self.mean = None
        self.std = None

    def fit_normalizer(self, telemetry_dataset):
        """
        Calculates mean and standard deviation of node features across the dataset.
        Telemetry features per node: [voltage_magnitude, voltage_angle, active_power, reactive_power]
        """
        all_features = []
        for sample in telemetry_dataset:
            # Gather features for all 9 nodes
            for node in range(9):
                v = sample["voltages"][node]
                a = sample["angles"][node]
                p = sample["active_powers"][node]
                q = sample["reactive_powers"][node]
                all_features.append([v, a, p, q])
                
        all_features = np.array(all_features)
        self.mean = np.mean(all_features, axis=0)
        self.std = np.std(all_features, axis=0)
        # Avoid division by zero
        self.std[self.std == 0] = 1.0
        
        print(f"[INFO] Data Normalizer Fitted:")
        print(f"       Means (V, Ang, P, Q): {self.mean}")
        print(f"       Stds  (V, Ang, P, Q): {self.std}")

    def normalize_features(self, node_features):
        """Applies Z-score standardization to node features."""
        if self.mean is None:
            raise ValueError("Normalizer has not been fitted yet!")
        return (node_features - self.mean) / self.std

    def telemetry_to_graph(self, sample):
        """Converts a single co-simulation telemetry dictionary to a PyG Data object."""
        v = np.array(sample["voltages"])
        a = np.array(sample["angles"])
        p = np.array(sample["active_powers"])
        q = np.array(sample["reactive_powers"])
        
        raw_features = np.vstack([v, a, p, q]).T # Shape: [9, 4]
        norm_features = self.normalize_features(raw_features)
        
        x = torch.tensor(norm_features, dtype=torch.float)
        y = torch.tensor([sample["attack"]], dtype=torch.float)
        
        # Save raw values inside the data object for physics checks
        data = Data(
            x=x,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr,
            y=y,
            v_raw=torch.tensor(v, dtype=torch.float),
            a_raw=torch.tensor(a, dtype=torch.float),
            p_raw=torch.tensor(p, dtype=torch.float),
            q_raw=torch.tensor(q, dtype=torch.float),
            breaker=torch.tensor(sample["breakers"], dtype=torch.float),
            time=torch.tensor([sample["time"]], dtype=torch.float)
        )
        return data

    def build_sliding_windows(self, telemetry_dataset, window_size=10):
        """
        Creates a list of sliding window sequences of graphs.
        Returns a list of tuples: (sequence_of_graphs, label)
        """
        # Fit normalizer if not already fitted
        if self.mean is None:
            self.fit_normalizer(telemetry_dataset)
            
        graphs = [self.telemetry_to_graph(s) for s in telemetry_dataset]
        
        sequences = []
        for i in range(len(graphs) - window_size + 1):
            window = graphs[i:i + window_size]
            # The window label is 1 if any step in the window has an attack
            label = torch.tensor([1.0 if any(g.y.item() == 1.0 for g in window) else 0.0], dtype=torch.float)
            sequences.append((window, label))
            
        return sequences

if __name__ == "__main__":
    import json
    # Simple check script
    print("[RUNNING] Testing graph data converter...")
    with open("simulation_data.json", "r") as f:
        raw_data = json.load(f)
        
    engineer = GraphDataEngineer()
    windows = engineer.build_sliding_windows(raw_data[:50], window_size=10)
    print(f"[SUCCESS] Built {len(windows)} sequence windows.")
    print("Graph node features shape:", windows[0][0][0].x.shape)
    print("Graph edge_index shape:", windows[0][0][0].edge_index.shape)
    print("Graph edge_attr shape:", windows[0][0][0].edge_attr.shape)
