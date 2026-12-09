
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv
import networkx as nx

torch.set_num_threads(32)

print("="*80)
print("PHASE 1: Master Regulator Inference (Data-Driven Source Discovery)")
print("="*80)

# Load DE Data
de_df = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))

# Load DoRothEA TF-Target Data
dorothea_df = pd.read_csv("data/omnipath_dorothea.tsv", sep="\t")
dorothea_df = dorothea_df[dorothea_df["dorothea_level"].isin(["A", "B"])]

# Calculate TF Activity Score (Simplified VIPER approach)
tf_scores = {}
for tf, group in dorothea_df.groupby("source_genesymbol"):
    score = 0
    targets_counted = 0
    for _, row in group.iterrows():
        target = row["target_genesymbol"]
        if target in logfc_map:
            # Determine sign
            sign = 1 if row["is_stimulation"] and not row["is_inhibition"] else (-1 if row["is_inhibition"] else 1)
            score += sign * logfc_map[target]
            targets_counted += 1
    if targets_counted >= 3: # Must have at least 3 DE targets
        tf_scores[tf] = score / np.sqrt(targets_counted)

top_tfs = sorted(tf_scores.keys(), key=lambda x: abs(tf_scores[x]), reverse=True)[:10]
print(f"Top 10 Inferred Master Regulators (Data-Driven P_A): {top_tfs}")

print("\n" + "="*80)
print("PHASE 2: GAT Data Construction")
print("="*80)

# Load base network
himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
edges = []
for _, row in himp_net.iterrows():
    edges.append((row["ProtA"], row["ProtB"]))
    edges.append((row["ProtB"], row["ProtA"])) # Make symmetric

# Add TF edges
for _, row in dorothea_df.iterrows():
    if row["source_genesymbol"] in logfc_map and row["target_genesymbol"] in logfc_map:
        edges.append((row["source_genesymbol"], row["target_genesymbol"]))

# Build Node Index
nodes = list(set([u for u, v in edges] + [v for u, v in edges]))
node_to_idx = {n: i for i, n in enumerate(nodes)}
idx_to_node = {i: n for i, n in enumerate(nodes)}

# Build edge_index tensor
edge_index = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()

# Build Features (X) and Targets (Y)
X = torch.zeros((len(nodes), 1), dtype=torch.float)
Y = torch.zeros((len(nodes), 1), dtype=torch.float)

for i, node in enumerate(nodes):
    if node in logfc_map:
        Y[i, 0] = logfc_map[node]
        if node in top_tfs:
            X[i, 0] = logfc_map[node] # Only Sources have initial signal

# Build Train Mask (Sink Nodes)
with open("data/scratch/top10_pathway_genes.txt", "r") as f:
    P_B = [line.strip() for line in f.readlines()]
    
train_mask = torch.zeros(len(nodes), dtype=torch.bool)
for i, node in enumerate(nodes):
    if node in P_B and node in logfc_map and logfc_map[node] != 0:
        train_mask[i] = True

print(f"Network: {len(nodes)} nodes, {edge_index.shape[1]} edges.")
print(f"Train Mask (Active Pathway Effectors): {train_mask.sum().item()}")

print("\n" + "="*80)
print("PHASE 3: Graph Attention Network Training (Dynamic Edge Weighting)")
print("="*80)

class GATNet(torch.nn.Module):
    def __init__(self):
        super(GATNet, self).__init__()
        self.gat1 = GATConv(1, 4, heads=2, concat=True)
        self.gat2 = GATConv(8, 1, heads=1, concat=False)

    def forward(self, x, edge_index):
        x, alpha1 = self.gat1(x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        x, alpha2 = self.gat2(x, edge_index, return_attention_weights=True)
        return x, alpha1, alpha2

def log_cosh_loss(pred, target):
    diff = pred - target
    # Scale invariance trick
    denom = torch.sum(pred**2)
    if denom == 0: return torch.tensor(1000.0, requires_grad=True)
    c_scale = torch.sum(pred * target) / denom
    diff = (pred * c_scale) - target
    return torch.sum(torch.where(torch.abs(diff) < 15, torch.log(torch.cosh(diff)), torch.abs(diff) - np.log(2)))

model = GATNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

for epoch in range(150):
    model.train()
    optimizer.zero_grad()
    out, _, _ = model(X, edge_index)
    loss = log_cosh_loss(out[train_mask], Y[train_mask])
    loss.backward()
    optimizer.step()
    if epoch % 30 == 0:
        print(f"Epoch {epoch:03d} | Log-Cosh Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    out, alpha1, alpha2 = model(X, edge_index)
    preds = out[train_mask].squeeze()
    obs = Y[train_mask].squeeze()
    
    pearson_r = torch.corrcoef(torch.stack([preds, obs]))[0, 1].item()
    print(f"\nGAT Final Sink Pearson r: {pearson_r:.4f}")

print("\n" + "="*80)
print("PHASE 4: S.P.I.N.E. Mechanism Extraction via GAT Attention Coefficients")
print("="*80)

# Extract attention weights from Layer 1
att_edge_index = alpha1[0]
att_weights = alpha1[1].mean(dim=1).detach().numpy() # Average across heads

# Build NetworkX Graph
G = nx.DiGraph()
for i in range(att_edge_index.shape[1]):
    u = idx_to_node[att_edge_index[0, i].item()]
    v = idx_to_node[att_edge_index[1, i].item()]
    w = att_weights[i]
    if not G.has_edge(u, v):
        G.add_edge(u, v, weight=0.0)
    G[u][v]["weight"] = max(G[u][v]["weight"], w)

# Calculate cost = 1 / (weight + epsilon)
for u, v, d in G.edges(data=True):
    d["cost"] = 1.0 / (d["weight"] + 1e-6)

source_tf = top_tfs[0]
target_effector = "ECSIT" # Our canonical target from previous analyses

try:
    path = nx.shortest_path(G, source=source_tf, target=target_effector, weight="cost")
    print(f"Mathematical Optimal Cascade from {source_tf} to {target_effector}:")
    print(" -> ".join(path))
except nx.NetworkXNoPath:
    print(f"No directed path found from {source_tf} to {target_effector} under current attention constraints.")

print("="*80)

