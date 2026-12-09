import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
import warnings
warnings.filterwarnings("ignore")

print("="*80)
print("EXECUTING LOG-SCALE ABLATION (MEAN + SE)")
print("="*80)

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
y_target = Y_obs[active_idx]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])

# 2. Deconvolution
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

evals, evecs = eigh(W_dense)
evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

costs_base = np.zeros_like(W_dir)
valid_edges = W_dir > 0
costs_base[valid_edges] = -np.log(W_dir[valid_edges])

# 3. Identify Top 10 Targets
top_10_indices = np.argsort(pi_target)[-10:][::-1]
top_10_global_idx = active_idx[top_10_indices]
top_10_names = [nodes[idx] for idx in top_10_global_idx]

# Edge retention sequence
k_edges_to_keep = [150000, 50000, 10000, 5000, 1000, 500, 250, 100, 50, 20, 10, 5, 2, 1]
results = {name: [] for name in top_10_names}

for global_t_idx, name in zip(top_10_global_idx, top_10_names):
    Y_masked = Y_obs.copy()
    Y_masked[global_t_idx] = 0.0
    
    D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=global_t_idx, return_predecessors=True)
    
    edge_temp = np.zeros_like(W_dense)
    for i in range(N):
        curr = i
        while curr != global_t_idx and curr >= 0:
            p = pred[curr]
            if p < 0: break
            edge_temp[p, curr] += 1
            edge_temp[curr, p] += 1
            curr = p
            
    active_temps = edge_temp[valid_edges]
    baseline_pred = None
    
    for k in k_edges_to_keep:
        if k >= len(active_temps): threshold = -1
        else: threshold = np.partition(active_temps, -k)[-k]
            
        costs_ablated = np.zeros_like(costs_base)
        keep_mask = (edge_temp >= threshold) & valid_edges
        costs_ablated[keep_mask] = costs_base[keep_mask]
        
        D_ablated = shortest_path(sp.csr_matrix(costs_ablated), method='auto', directed=True)
        D_ablated[np.isinf(D_ablated)] = 99999.0
        
        W_decay = np.exp(-0.60 * D_ablated)
        np.fill_diagonal(W_decay, 0)
        rs = W_decay.sum(axis=1)
        rs[rs == 0] = 1
        W_decay_norm = W_decay / rs[:, None]
        
        y_pred = W_decay_norm.dot(Y_masked)[global_t_idx]
        
        if baseline_pred is None: baseline_pred = y_pred
        retention = np.abs(y_pred) / (np.abs(baseline_pred) + 1e-12)
        results[name].append(retention)

# Save Raw Data
df = pd.DataFrame(results)
df["Edges_Retained"] = k_edges_to_keep
df.to_csv("data/scratch/ablation_raw_results.csv", index=False)

# Compute Mean and SE
means = df[top_10_names].mean(axis=1).values
stds = df[top_10_names].std(axis=1).values
se = stds / np.sqrt(len(top_10_names))
x = np.array(k_edges_to_keep)

# 5. Plotting
plt.style.use("dark_background")
plt.figure(figsize=(10, 6))

plt.plot(x, means, color="#00ffcc", linewidth=3, marker='o', markersize=8, label="Mean Prediction Retention")
plt.fill_between(x, means - se, means + se, color="#00ffcc", alpha=0.3, label="Standard Error (n=10)")

plt.axhline(1.0, color='white', linestyle='--', linewidth=2, alpha=0.5, label="Baseline (Full Network)")
plt.xscale('log')
plt.gca().invert_xaxis()  # Max edges on left, 1 edge on right
plt.xlabel("Number of 'Hot' Edges Retained (Log Scale)", fontsize=14, fontweight='bold')
plt.ylabel("Relative Prediction Magnitude Retention", fontsize=14, fontweight='bold')
plt.title("TIC10 Pathway Concentration Surge (Mean \u00b1 SE)", fontsize=16, fontweight='bold')

plt.grid(True, alpha=0.2)
plt.legend(loc='upper left', fontsize=12)

plt.tight_layout()
plt.savefig("figures/scratch/tic10_ablation_mean_se.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/tic10_ablation_mean_se.png")
