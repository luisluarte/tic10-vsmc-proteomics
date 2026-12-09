import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

print("Evaluating Forward Prediction on the 150-Edge Subnetwork...")

# 1. Load Data
de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
de_res["pi_score"] = np.abs(de_res["logFC"]) * -np.log10(de_res["adj.P.Val"] + 1e-300)
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
pi_map = dict(zip(de_res["ID"], de_res["pi_score"]))

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map: Y_obs[i] = logfc_map[n]
active_idx = np.where(Y_obs != 0)[0]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])

# 2. Base Deconvolution
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

evals, evecs = eigh(W_dense)
evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

valid_edges = W_dir > 0
costs_base = np.zeros_like(W_dir)
costs_base[valid_edges] = -np.log(W_dir[valid_edges])

top_10_indices = np.argsort(pi_target)[-10:][::-1]
top_10_global_idx = active_idx[top_10_indices]
top_10_names = [nodes[idx] for idx in top_10_global_idx]

# 3. Extract 150-Edge Subnetwork
edge_temp = np.zeros_like(W_dense)
for global_t_idx in top_10_global_idx:
    D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=global_t_idx, return_predecessors=True)
    for i in range(N):
        curr = i
        while curr != global_t_idx and curr >= 0:
            p = pred[curr]
            if p < 0: break
            edge_temp[p, curr] += 1
            edge_temp[curr, p] += 1
            curr = p

active_temps = edge_temp[valid_edges]
threshold = np.partition(active_temps, -150)[-150]
keep_mask = (edge_temp >= threshold) & valid_edges

costs_sub = np.zeros_like(costs_base)
costs_sub[keep_mask] = costs_base[keep_mask]

# 4. Forward Prediction Test
def predict_targets(costs_matrix, gamma=0.60):
    D = shortest_path(sp.csr_matrix(costs_matrix), method='auto', directed=True)
    D[np.isinf(D)] = 99999.0
    W_decay = np.exp(-gamma * D)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    W_decay_norm = W_decay / rs[:, None]
    
    # Mask ALL 10 red nodes simultaneously
    Y_injected = Y_obs.copy()
    Y_injected[top_10_global_idx] = 0.0
    
    # Predict the 10 red nodes
    preds = W_decay_norm.dot(Y_injected)[top_10_global_idx]
    return preds

preds_base = predict_targets(costs_base)
preds_sub = predict_targets(costs_sub)
true_vals = Y_obs[top_10_global_idx]

# Performance Metrics
from scipy.stats import spearmanr
corr_base, _ = spearmanr(true_vals, preds_base)
corr_sub, _ = spearmanr(true_vals, preds_sub)

print("\n" + "="*80)
print("ZERO-SHOT FORWARD PREDICTION: TRUE DE (BLUE NODES) -> TARGET DE (RED NODES)")
print("="*80)
print(f"{'Target Protein':<15} | {'True LogFC':<12} | {'Pred (Full Net)':<18} | {'Pred (150-Edge Net)'}")
print("-" * 80)
for i, name in enumerate(top_10_names):
    print(f"{name:<15} | {true_vals[i]:>12.4f} | {preds_base[i]:>18.4f} | {preds_sub[i]:>18.4f}")
print("="*80)
print(f"Spearman Rank Correlation (Full Net): {corr_base:.4f}")
print(f"Spearman Rank Correlation (150-Edge): {corr_sub:.4f}")

# Plotting
plt.style.use("dark_background")
plt.figure(figsize=(10, 6))

plt.scatter(true_vals, preds_base, color='gray', alpha=0.6, s=100, label=f'Full Network (r={corr_base:.2f})')
plt.scatter(true_vals, preds_sub, color='#ff3333', s=100, label=f'150-Edge Subnetwork (r={corr_sub:.2f})')

m_base, b_base = np.polyfit(true_vals, preds_base, 1)
m_sub, b_sub = np.polyfit(true_vals, preds_sub, 1)
x_range = np.linspace(min(true_vals), max(true_vals), 100)

plt.plot(x_range, m_base*x_range + b_base, color='gray', linestyle='--', alpha=0.5)
plt.plot(x_range, m_sub*x_range + b_sub, color='#ff3333', linestyle='-', linewidth=2)

plt.axhline(0, color='white', alpha=0.2)
plt.axvline(0, color='white', alpha=0.2)
plt.xlabel("True Biological LogFC (10 Red Targets)", fontsize=14, fontweight='bold')
plt.ylabel("Predicted LogFC (Injected from Blue Nodes)", fontsize=14, fontweight='bold')
plt.title("Forward Propagation: Network Noise vs Pure Cascade", fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.1)

for i, name in enumerate(top_10_names):
    plt.annotate(name, (true_vals[i], preds_sub[i]), textcoords="offset points", xytext=(0,10), ha='center', color='white', fontsize=9)

plt.tight_layout()
plt.savefig("figures/scratch/tic10_forward_eval.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/tic10_forward_eval.png")
