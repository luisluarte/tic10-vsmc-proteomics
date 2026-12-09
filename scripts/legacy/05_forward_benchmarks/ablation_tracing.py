import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
import warnings
warnings.filterwarnings("ignore")

print("="*80)
print("EXECUTING TARGET-SPECIFIC EDGE ABLATION (TIC10 PATHWAY TRACING)")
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
Pi_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map: 
        Y_obs[i] = logfc_map[n]
        Pi_obs[i] = pi_map[n]

active_idx = np.where(Y_obs != 0)[0]
y_target = Y_obs[active_idx]
pi_target = Pi_obs[active_idx]

# 2. Deconvolution to get Base Costs
print("Computing Base Network Deconvolution...")
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

evals, evecs = eigh(W_dense)
max_e = np.max(np.abs(evals))
evals_norm = evals / (max_e + 1e-8)
evals_dir = evals_norm / (1.0 + evals_norm)
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

# Fix: Create TRUE sparse costs (0 means no edge, not cost 0)
costs_base = np.zeros_like(W_dir)
valid_edges = W_dir > 0
costs_base[valid_edges] = -np.log(W_dir[valid_edges])

# 3. Identify Top 10 Downstream Targets
top_10_indices = np.argsort(pi_target)[-10:][::-1]
top_10_global_idx = active_idx[top_10_indices]
top_10_names = [nodes[idx] for idx in top_10_global_idx]
print(f"\nTop 10 Downstream Phenotypes (Targets): {', '.join(top_10_names)}")

# 4. Perform Ablation for Each Target
ablation_percentiles = [0, 50, 75, 90, 95, 98, 99, 99.5, 99.9, 99.99]
results = {name: [] for name in top_10_names}

for t_idx, global_t_idx, name in zip(top_10_indices, top_10_global_idx, top_10_names):
    print(f"\nTracing pathways for {name}...")
    
    Y_masked = Y_obs.copy()
    Y_masked[global_t_idx] = 0.0
    
    # Calculate shortest paths
    D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=global_t_idx, return_predecessors=True)
    
    # Calculate Edge Temperatures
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
    
    for perc in ablation_percentiles:
        if perc == 0:
            threshold = -1
        else:
            threshold = np.percentile(active_temps, perc)
            
        # FAST ABLATION
        costs_ablated = np.zeros_like(costs_base)
        keep_mask = (edge_temp > threshold) & valid_edges
        costs_ablated[keep_mask] = costs_base[keep_mask]
        
        D_ablated = shortest_path(sp.csr_matrix(costs_ablated), method='auto', directed=True)
        D_ablated[np.isinf(D_ablated)] = 99999.0
        
        # Propagate (Gamma = 0.6)
        W_decay = np.exp(-0.60 * D_ablated)
        np.fill_diagonal(W_decay, 0)
        rs = W_decay.sum(axis=1)
        rs[rs == 0] = 1
        W_decay_norm = W_decay / rs[:, None]
        
        y_pred = W_decay_norm.dot(Y_masked)[global_t_idx]
        
        if baseline_pred is None:
            baseline_pred = y_pred
            
        retention = np.abs(y_pred) / (np.abs(baseline_pred) + 1e-12)
        results[name].append(retention)

# 5. Plotting
plt.style.use("dark_background")
plt.figure(figsize=(12, 8))

colors = plt.cm.rainbow(np.linspace(0, 1, 10))
for color, name in zip(colors, top_10_names):
    plt.plot(ablation_percentiles, results[name], marker='o', linewidth=2, color=color, label=name)

plt.axhline(1.0, color='white', linestyle='--', alpha=0.3)
plt.axvline(90, color='red', linestyle=':', alpha=0.5)
plt.axvline(99, color='red', linestyle=':', alpha=0.5)
plt.xlabel("Percentage of Cold Edges Ablated (%)", fontsize=14, fontweight='bold')
plt.ylabel("Prediction Magnitude Retention (Relative to 0% Ablation)", fontsize=14, fontweight='bold')
plt.title("Target-Specific Pathway Ablation (Hunting for the Elbow)", fontsize=16, fontweight='bold')

plt.xlim(-2, 100)
plt.grid(True, alpha=0.2)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)

plt.tight_layout()
plt.savefig("figures/scratch/tic10_ablation_elbow.png", dpi=300, bbox_inches="tight")
print("\nPlot saved to scratch/tic10_ablation_elbow.png")
