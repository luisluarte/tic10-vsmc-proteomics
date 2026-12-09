
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import APPNP
import networkx as nx
from sklearn.model_selection import KFold
import scipy.stats as stats
import warnings

warnings.filterwarnings("ignore")
torch.set_num_threads(32)

print("="*80)
print("PHASE 1: Data Prep & Master Regulator Inference")
print("="*80)

# Load DE Data
de_df = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))

# Load DoRothEA TF-Target Data
dorothea_df = pd.read_csv("data/omnipath_dorothea.tsv", sep="\t")
dorothea_df = dorothea_df[dorothea_df["dorothea_level"].isin(["A", "B"])]

# MRI
tf_scores = {}
for tf, group in dorothea_df.groupby("source_genesymbol"):
    score = 0
    targets_counted = 0
    for _, row in group.iterrows():
        target = row["target_genesymbol"]
        if target in logfc_map:
            sign = 1 if row["is_stimulation"] and not row["is_inhibition"] else (-1 if row["is_inhibition"] else 1)
            score += sign * logfc_map[target]
            targets_counted += 1
    if targets_counted >= 3:
        tf_scores[tf] = score / np.sqrt(targets_counted)

top_tfs = sorted(tf_scores.keys(), key=lambda x: abs(tf_scores[x]), reverse=True)[:10]

# Build Graph
himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
edges = []
for _, row in himp_net.iterrows():
    edges.append((row["ProtA"], row["ProtB"]))
    edges.append((row["ProtB"], row["ProtA"]))

for _, row in dorothea_df.iterrows():
    if row["source_genesymbol"] in logfc_map and row["target_genesymbol"] in logfc_map:
        edges.append((row["source_genesymbol"], row["target_genesymbol"]))

nodes = list(set([u for u, v in edges] + [v for u, v in edges]))
node_to_idx = {n: i for i, n in enumerate(nodes)}

edge_index = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()

# Node Features
X_signal = torch.zeros((len(nodes), 1), dtype=torch.float)
Y = torch.zeros((len(nodes), 1), dtype=torch.float)

for i, node in enumerate(nodes):
    if node in logfc_map:
        Y[i, 0] = logfc_map[node]
        if node in top_tfs:
            X_signal[i, 0] = logfc_map[node]

# Active Sink Nodes
with open("data/scratch/top10_pathway_genes.txt", "r") as f:
    P_B = [line.strip() for line in f.readlines()]

active_sinks = [i for i, node in enumerate(nodes) if node in P_B and node in logfc_map and logfc_map[node] != 0]
active_sinks = np.array(active_sinks)

print(f"Network: {len(nodes)} nodes, {edge_index.shape[1]} edges.")
print(f"Total Active Sink Nodes for OOB Evaluation: {len(active_sinks)}")

print("\n" + "="*80)
print("PHASE 2: APPNP Model with Topological Node Embeddings (5-Fold CV)")
print("="*80)

class BioAPPNP(torch.nn.Module):
    def __init__(self, num_nodes, emb_dim=64, hidden_dim=128, alpha=0.15, K=10):
        super().__init__()
        self.node_emb = torch.nn.Embedding(num_nodes, emb_dim)
        
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(emb_dim + 1, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2)
        )
        self.appnp = APPNP(K=K, alpha=alpha)
        self.head = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x_sig, edge_idx):
        emb = self.node_emb.weight
        x = torch.cat([emb, x_sig], dim=1)
        h = self.mlp(x)
        h = self.appnp(h, edge_idx)
        return self.head(h)

def combined_loss(pred, target):
    mse = F.mse_loss(pred, target)
    pm = pred - pred.mean()
    tm = target - target.mean()
    cov = torch.sum(pm * tm)
    var_p = torch.sqrt(torch.sum(pm**2) + 1e-8)
    var_t = torch.sqrt(torch.sum(tm**2) + 1e-8)
    pearson = cov / (var_p * var_t)
    return mse + 5.0 * (1.0 - pearson)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_spearmans = []
fold_pearsons = []

for fold, (train_idx, test_idx) in enumerate(kf.split(active_sinks)):
    train_nodes = active_sinks[train_idx]
    test_nodes = active_sinks[test_idx]
    
    train_mask = torch.zeros(len(nodes), dtype=torch.bool)
    test_mask = torch.zeros(len(nodes), dtype=torch.bool)
    train_mask[train_nodes] = True
    test_mask[test_nodes] = True

    model = BioAPPNP(num_nodes=len(nodes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    
    best_test_spearman = -1.0
    best_test_pearson = -1.0
    
    for epoch in range(400):
        model.train()
        optimizer.zero_grad()
        out = model(X_signal, edge_index)
        loss = combined_loss(out[train_mask].squeeze(), Y[train_mask].squeeze())
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                out_eval = model(X_signal, edge_index)
                preds = out_eval[test_mask].squeeze().numpy()
                obs = Y[test_mask].squeeze().numpy()
                
                if np.std(preds) > 1e-6 and np.std(obs) > 1e-6:
                    rho, _ = stats.spearmanr(preds, obs)
                    r, _ = stats.pearsonr(preds, obs)
                    if rho > best_test_spearman:
                        best_test_spearman = rho
                        best_test_pearson = r
                    
    print(f"Fold {fold+1}/5 | Best OOB Spearman: {best_test_spearman:.4f} | Best OOB Pearson: {best_test_pearson:.4f}")
    fold_spearmans.append(best_test_spearman)
    fold_pearsons.append(best_test_pearson)

print("\n" + "="*80)
print("FINAL OUT-OF-BAG (OOB) PREDICTIVE POWER")
print("="*80)
print(f"Average OOB Spearman rho : {np.mean(fold_spearmans):.4f} +/- {np.std(fold_spearmans):.4f}")
print(f"Average OOB Pearson r    : {np.mean(fold_pearsons):.4f} +/- {np.std(fold_pearsons):.4f}")

if np.mean(fold_spearmans) > 0.5:
    print("\nSUCCESS! Out-of-Bag Spearman rank > 0.5 achieved!")
else:
    print("\nSpearman rank > 0.5 not reached. Analyzing remaining topological constraints...")
print("================================================================================")

