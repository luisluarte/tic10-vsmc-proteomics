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
print("PROOF OF OPTIMALITY 2: TARGET-SPECIFIC NULL DISTRIBUTION")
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
W_dense = sp.coo_matrix((himp_net["theta"], ([node_idx[u] for u in himp_net["ProtA"]], [node_idx[v] for v in himp_net["ProtB"]])), shape=(N, N)).toarray()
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
true_10_global_idx = active_idx[top_10_indices]
y_true = Y_obs[true_10_global_idx]

# Constraints: The targets themselves CANNOT be the source.
bounds = [(-5.0, 5.0)] * N
for idx in true_10_global_idx:
    bounds[idx] = (0.0, 0.0)

def compute_subgraph_loss(target_indices):
    edge_temp = np.zeros_like(W_dense)
    for g_idx in target_indices:
        D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=g_idx, return_predecessors=True)
        for i in range(N):
            curr = i
            while curr != g_idx and curr >= 0:
                p = pred[curr]
                if p < 0: break
                edge_temp[p, curr] += 1
                edge_temp[curr, p] += 1
                curr = p
    
    active_temps = edge_temp[valid_edges]
    if len(active_temps) <= 150: return 999.0
    threshold = np.partition(active_temps, -150)[-150]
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
    
    T_sub = T_full[true_10_global_idx, :] # Always map to the TRUE 10 DE targets!
    
    def loss_and_grad(x):
        diff = T_sub.dot(x) - y_true
        loss_data = np.sum(np.log(np.cosh(diff)))
        grad_data = T_sub.T.dot(np.tanh(diff))
        
        alpha = 0.1; l1_ratio = 0.95
        l1_smooth = np.sum(np.sqrt(x**2 + 1e-8) - 1e-4)
        grad_l1 = x / np.sqrt(x**2 + 1e-8)
        l2_loss = 0.5 * np.sum(x**2)
        grad_l2 = x
        return loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss), grad_data + alpha * (l1_ratio * grad_l1 + (1 - l1_ratio) * grad_l2)
        
    res = minimize(loss_and_grad, x0=np.zeros(N), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 300, 'ftol': 1e-5})
    return res.fun

print("Computing True Biological Subgraph Loss...")
true_loss = compute_subgraph_loss(true_10_global_idx)
print(f"True Loss: {true_loss:.4f}")

print("Computing Null Distribution (100 Random Subgraphs)...")
np.random.seed(42)
null_losses = []
valid_random_nodes = np.setdiff1d(active_idx, true_10_global_idx)

for i in range(100):
    random_10 = np.random.choice(valid_random_nodes, 10, replace=False)
    l = compute_subgraph_loss(random_10)
    null_losses.append(l)
    if (i+1) % 10 == 0: print(f"  [{i+1}/100] Null iterations complete.")

# Plotting
plt.style.use("dark_background")
plt.figure(figsize=(10, 6))

plt.hist(null_losses, bins=15, color='gray', alpha=0.7, label='Null Subgraphs (Random Target Topology)')
plt.axvline(true_loss, color='#00ffcc', linewidth=4, label=f'True TIC10 Subgraph (Loss: {true_loss:.2f})')

p_val = np.sum(np.array(null_losses) <= true_loss) / len(null_losses)
plt.title(f"Subgraph Specificity Proof (Empirical P-Value < {max(p_val, 0.01):.2f})", fontsize=16, fontweight='bold')
plt.xlabel("Inverse Optimizer Final Loss", fontsize=14, fontweight='bold')
plt.ylabel("Frequency", fontsize=14, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("figures/scratch/subgraph_optimality_null.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/subgraph_optimality_null.png")
