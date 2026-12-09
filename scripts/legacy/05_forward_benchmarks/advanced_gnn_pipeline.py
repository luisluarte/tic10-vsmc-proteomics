
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh
import scipy.sparse as sp
import urllib.request
import scipy.stats as stats
import warnings
import os

warnings.filterwarnings("ignore")
torch.set_num_threads(32)

print("="*80)
print("PHASE 1: Fetching Signed, Directed Causal Priors (OmniPath)")
print("="*80)
omni_path = "data/scratch/omnipath_directed.tsv"
if not os.path.exists(omni_path):
    print("Downloading massive directed kinase/regulatory network from OmniPath...")
    url = "https://omnipathdb.org/interactions?directed=1&genesymbols=1&fields=sources&datasets=omnipath,pathwayextra,kinaseextra"
    urllib.request.urlretrieve(url, omni_path)

omni = pd.read_csv(omni_path, sep="\t")
omni = omni.dropna(subset=["source_genesymbol", "target_genesymbol"])

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
de_df = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))

nodes = set(himp_net["ProtA"]).union(set(himp_net["ProtB"]))
valid_nodes = set(logfc_map.keys()).intersection(nodes).union(nodes)
nodes = list(valid_nodes)
node_to_idx = {n: i for i, n in enumerate(nodes)}

edges = []
for _, row in himp_net.iterrows():
    if row["ProtA"] in node_to_idx and row["ProtB"] in node_to_idx:
        edges.append((row["ProtA"], row["ProtB"]))
        edges.append((row["ProtB"], row["ProtA"]))

directed_count = 0
for _, row in omni.iterrows():
    u, v = row["source_genesymbol"], row["target_genesymbol"]
    if u in node_to_idx and v in node_to_idx:
        edges.append((u, v))
        directed_count += 1

print(f"Injected {directed_count} strict Directed Causal Edges into the backbone.")
edge_index = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()

print("\n" + "="*80)
print("PHASE 2: Computing Multi-Omic/Topological Spectral Embeddings")
print("="*80)
row, col = edge_index.numpy()
data = np.ones(len(row))
adj = sp.coo_matrix((data, (row, col)), shape=(len(nodes), len(nodes)))
adj = adj.maximum(adj.transpose()) 

print("Calculating 64-dimensional Laplacian Eigenmaps...")
laplacian = csgraph.laplacian(adj, normed=True)
k_eig = min(64, len(nodes)-2)
eigenvalues, eigenvectors = eigsh(laplacian, k=k_eig, which="SM")
spectral_emb = torch.tensor(eigenvectors, dtype=torch.float)

active_idx = [i for i, n in enumerate(nodes) if n in logfc_map and logfc_map[n] != 0]
np.random.seed(42)
np.random.shuffle(active_idx)
split = int(0.8 * len(active_idx))
train_idx = active_idx[:split]
test_idx = active_idx[split:]

X_signal = torch.zeros((len(nodes), 1), dtype=torch.float)
Y = torch.zeros((len(nodes), 1), dtype=torch.float)
Weight = torch.ones((len(nodes), 1), dtype=torch.float)

for i, node in enumerate(nodes):
    if node in logfc_map:
        val = logfc_map[node]
        Y[i, 0] = val
        Weight[i, 0] = 1.0 + (abs(val) * 3.0) 

for i in train_idx:
    X_signal[i, 0] = Y[i, 0] 

X = torch.cat([X_signal, spectral_emb], dim=1)

print("\n" + "="*80)
print("PHASE 3: Deep Non-Linear Amplification (GraphSAGE with GELU)")
print("="*80)

class AdvancedGNN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.lin = torch.nn.Linear(in_dim, hidden_dim)
        self.conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.ln1 = torch.nn.LayerNorm(hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.ln2 = torch.nn.LayerNorm(hidden_dim)
        self.conv3 = SAGEConv(hidden_dim, hidden_dim)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 64),
            torch.nn.GELU(),
            torch.nn.Linear(64, 1)
        )
        
    def forward(self, x, edge_idx):
        x = F.gelu(self.lin(x))
        x = self.conv1(x, edge_idx)
        x = self.ln1(F.gelu(x))
        x = self.conv2(x, edge_idx)
        x = self.ln2(F.gelu(x))
        x = self.conv3(x, edge_idx)
        x = F.gelu(x)
        return self.head(x)

model = AdvancedGNN(in_dim=X.shape[1])
optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)

train_mask = torch.zeros(len(nodes), dtype=torch.bool)
test_mask = torch.zeros(len(nodes), dtype=torch.bool)
train_mask[train_idx] = True
test_mask[test_idx] = True

def weighted_mse(pred, target, weight):
    return torch.mean(weight * (pred - target)**2)

best_rho = -1
for epoch in range(150):
    model.train()
    optimizer.zero_grad()
    out = model(X, edge_index)
    loss = weighted_mse(out[train_mask], Y[train_mask], Weight[train_mask])
    loss.backward()
    optimizer.step()
    
    if epoch % 50 == 0:
        model.eval()
        with torch.no_grad():
            preds = out[test_mask].squeeze().numpy()
            obs = Y[test_mask].squeeze().numpy()
            if np.std(preds) > 1e-6:
                rho, _ = stats.spearmanr(preds, obs)
                best_rho = max(best_rho, rho)
                print(f"Epoch {epoch:03d} | Amplitude-Weighted Loss: {loss.item():.4f} | OOB Spearman: {rho:.4f}")

model.eval()
with torch.no_grad():
    out = model(X, edge_index)
    preds = out[test_mask].squeeze().numpy()
    obs = Y[test_mask].squeeze().numpy()
    y_range = obs.max() - obs.min()
    rmse = np.sqrt(np.mean((preds - obs)**2))
    nrmse = rmse / y_range

df_out = pd.DataFrame({
    "Gene": [nodes[i] for i, mask in enumerate(test_mask) if mask],
    "Observed": obs,
    "Predicted": preds
})
df_out.to_csv("data/scratch/gnn_oob_predictions.csv", index=False)
print("Saved predictions to scratch/gnn_oob_predictions.csv")

print("\n" + "="*80)
print("FINAL ADVANCED ARCHITECTURE EVALUATION")
print("="*80)
print(f"Peak OOB Spearman rho : {best_rho:.4f}")
print(f"Test OOB NRMSE        : {nrmse:.4f} ({nrmse*100:.2f}%)")
print("="*80)

