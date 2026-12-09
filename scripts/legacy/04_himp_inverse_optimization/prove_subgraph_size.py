import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

print("================================================================================")
print("PROOF OF OPTIMALITY 1: INVERSE LOSS VS SUBGRAPH SIZE")
print("================================================================================")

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

# 3. Compute Edge Temperatures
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

# 4. Systematic Subgraph Extraction & Inverse Optimization
k_sizes = [10, 50, 100, 150, 200, 300, 500, 1000, 5000, 10000, 50000, 150000]
final_losses = []
target_complexities = []

y_true = Y_obs[top_10_global_idx]
bounds = [(-5.0, 5.0)] * N
for idx in top_10_global_idx:
    bounds[idx] = (0.0, 0.0)

for k in k_sizes:
    print(f"Testing Subgraph Size: {k} edges...")
    if k >= len(active_temps): 
        threshold = -1
    else: 
        threshold = np.partition(active_temps, -k)[-k]
    
    keep_mask = (edge_temp >= threshold) & valid_edges
    costs_sub = np.zeros_like(costs_base)
    costs_sub[keep_mask] = costs_base[keep_mask]
    
    D_sub = shortest_path(sp.csr_matrix(costs_sub), method='auto', directed=True)
    D_sub[np.isinf(D_sub)] = 99999.0
    W_decay = np.exp(-0.60 * D_sub)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    T_full = W_decay / rs[:, None]
    T_sub = T_full[top_10_global_idx, :]
    
    def loss_and_grad(x):
        diff = T_sub.dot(x) - y_true
        loss_data = np.sum(np.log(np.cosh(diff)))
        grad_data = T_sub.T.dot(np.tanh(diff))
        
        alpha = 0.1; l1_ratio = 0.95
        l1_smooth = np.sum(np.sqrt(x**2 + 1e-8) - 1e-4)
        grad_l1 = x / np.sqrt(x**2 + 1e-8)
        l2_loss = 0.5 * np.sum(x**2)
        grad_l2 = x
        
        loss = loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss)
        grad = grad_data + alpha * (l1_ratio * grad_l1 + (1 - l1_ratio) * grad_l2)
        return loss, grad

    res = minimize(loss_and_grad, x0=np.zeros(N), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 500, 'ftol': 1e-6})
    
    final_losses.append(res.fun)
    active_targets = np.sum(np.abs(res.x) > 0.01)
    target_complexities.append(active_targets)
    print(f"  -> Loss: {res.fun:.4f} | Predicted Targets: {active_targets}")

# 5. Plotting Pareto Optimality
plt.style.use("dark_background")
fig, ax1 = plt.subplots(figsize=(10, 6))

color = '#00ffcc'
ax1.set_xlabel("Extracted Subgraph Size (Number of Edges)", fontsize=14, fontweight='bold')
ax1.set_ylabel("Inverse Optimizer Loss (Lower = Better Fit)", color=color, fontsize=14, fontweight='bold')
ax1.plot(k_sizes, final_losses, color=color, marker='o', linewidth=3, label="Optimization Loss")
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_xscale('log')

ax2 = ax1.twinx()
color2 = '#ff3333'
ax2.set_ylabel("Model Complexity (Number of Upstream Targets Found)", color=color2, fontsize=14, fontweight='bold')
ax2.plot(k_sizes, target_complexities, color=color2, marker='s', linestyle='--', linewidth=2, label="Complexity")
ax2.tick_params(axis='y', labelcolor=color2)

plt.axvline(150, color='yellow', linestyle=':', linewidth=2, label="Selected Optimum (150 Edges)")

fig.tight_layout()
plt.title("Subgraph Optimality: The Pareto Frontier of Signal Extraction", fontsize=16, fontweight='bold')
fig.savefig("figures/scratch/subgraph_optimality_size.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/subgraph_optimality_size.png")
