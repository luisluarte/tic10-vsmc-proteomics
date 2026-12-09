import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ndcg_score
from scipy.sparse.csgraph import shortest_path

print("="*80)
print("BUILDING k-NN GEODESIC DECAY MODEL")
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

# Setup masks and subsets
Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

rel_up = np.zeros(len(active_idx))
rel_down = np.zeros(len(active_idx))
rel_up[y_target > 0] = pi_target[y_target > 0]
rel_down[y_target < 0] = pi_target[y_target < 0]

def calculate_bi_ndcg(preds):
    if np.std(preds) == 0: return 0.0
    s_up = ndcg_score([rel_up], [preds])
    s_down = ndcg_score([rel_down], [-preds])
    return (s_up + s_down) / 2.0

# 2. k-NN Sparsification
print("Applying k-NN Topological Sparsification (k=20)...")
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()

W_knn = np.zeros_like(W_dense)
k = 20
for i in range(N):
    # Get indices of top k edges
    top_k_idx = np.argsort(W_dense[i])[-k:]
    W_knn[i, top_k_idx] = W_dense[i, top_k_idx]

# Ensure symmetric paths exist so geodesic distances don't break
W_knn = np.maximum(W_knn, W_knn.T)

# 3. Geodesic Distances
print("Computing Geodesic Riemannian Distances...")
costs_knn = np.zeros_like(W_knn)
mask = W_knn > 0
costs_knn[mask] = -np.log(W_knn[mask] + 1e-12)

D_knn_geo = shortest_path(sp.csr_matrix(costs_knn), method='auto', directed=True)
D_knn_geo[np.isinf(D_knn_geo)] = 99999.0

# 4. Optimize Decay Parameter (Gamma)
print("Optimizing Decay Parameter (\u03b3) via \u03c0-NDCG...")
best_gamma = 0
best_ndcg = 0
best_preds = None

for g in np.linspace(0.1, 5.0, 50):
    W_decay = np.exp(-g * D_knn_geo)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    W_decay_norm = W_decay / rs[:, None]
    
    Y_pred = W_decay_norm.dot(Y_masked)
    preds = Y_pred[active_idx, np.arange(len(active_idx))]
    
    ndcg = calculate_bi_ndcg(preds)
    if ndcg > best_ndcg:
        best_ndcg = ndcg
        best_gamma = g
        best_preds = preds

print(f"[OPTIMAL k-NN GEODESIC] \u03b3 = {best_gamma:.4f}  =>  \u03c0-NDCG = {best_ndcg:.4f}")

# 5. Calculate metrics for the plot using optimal predictions
up_mask = y_target > 0
down_mask = y_target < 0

# True / Pred values for UP
y_up_true = pi_target[up_mask]
y_up_pred = best_preds[up_mask]
true_up_ranks = len(y_up_true) - np.argsort(np.argsort(y_up_true)) 
pred_up_ranks = len(y_up_pred) - np.argsort(np.argsort(y_up_pred))
dcg_up = y_up_true / np.log2(pred_up_ranks + 1)
idcg_up = y_up_true / np.log2(true_up_ranks + 1)

# True / Pred values for DOWN
y_down_true = pi_target[down_mask]
y_down_pred = best_preds[down_mask]
true_down_ranks = len(y_down_true) - np.argsort(np.argsort(y_down_true))
pred_down_ranks = np.argsort(np.argsort(y_down_pred)) + 1
dcg_down = y_down_true / np.log2(pred_down_ranks + 1)
idcg_down = y_down_true / np.log2(true_down_ranks + 1)

# Combine for Node-level plot
pi_all = np.concatenate([y_up_true, y_down_true])
dcg_all = np.concatenate([dcg_up, dcg_down])
idcg_all = np.concatenate([idcg_up, idcg_down])
ndcg_ratio = dcg_all / (idcg_all + 1e-12)

# Compute Rolling Threshold NDCG
thresholds = np.percentile(pi_target[pi_target > 0], np.linspace(0, 95, 20))
rolling_ndcg = []
for t in thresholds:
    t_mask = pi_target >= t
    if np.sum(t_mask) < 5: continue
    
    t_y_target = y_target[t_mask]
    t_pi_target = pi_target[t_mask]
    t_preds = best_preds[t_mask]
    
    r_up = np.zeros(len(t_y_target))
    r_down = np.zeros(len(t_y_target))
    r_up[t_y_target > 0] = t_pi_target[t_y_target > 0]
    r_down[t_y_target < 0] = t_pi_target[t_y_target < 0]
    
    if np.std(t_preds) == 0: 
        rolling_ndcg.append(0)
        continue
        
    s_up = ndcg_score([r_up], [t_preds]) if np.sum(r_up) > 0 else 0
    s_down = ndcg_score([r_down], [-t_preds]) if np.sum(r_down) > 0 else 0
    
    if np.sum(r_up) > 0 and np.sum(r_down) > 0:
        rolling_ndcg.append((s_up + s_down) / 2.0)
    else:
        rolling_ndcg.append(s_up + s_down)

# 6. Create the Plot
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Panel A: Node-level
# Using a different color (Gold/Yellow) to represent the fixed architecture
ax1.scatter(pi_all, ndcg_ratio, alpha=0.5, color="#ffcc00", s=15, edgecolors='none')
ax1.set_xscale("log")
ax1.set_xlabel("Node \u03c0-score (Precision-Weighted Fold Change)", fontsize=12, fontweight='bold')
ax1.set_ylabel("Node NDCG Preservation Ratio (DCG / IDCG)", fontsize=12, fontweight='bold')
ax1.set_title("Individual Node Rank Preservation", fontsize=14, fontweight='bold')
ax1.axhline(1.0, color="#00ffcc", linestyle="--", linewidth=2, label="Perfect Rank Position")
ax1.grid(True, alpha=0.2)
ax1.legend()

# Panel B: Thresholded NDCG
ax2.plot(thresholds[:len(rolling_ndcg)], rolling_ndcg, marker="D", color="#ffcc00", linewidth=3, markersize=8)
ax2.set_xscale("log")
ax2.set_xlabel("Minimum \u03c0-score Threshold", fontsize=12, fontweight='bold')
ax2.set_ylabel("Subset \u03c0-NDCG", fontsize=12, fontweight='bold')
ax2.set_title("Model \u03c0-NDCG on Highly-Perturbed Subsets", fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.2)

plt.suptitle("Ultimate k-NN Geodesic Decay (\u03b3={:.2f}) NDCG Analysis".format(best_gamma), fontsize=18, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig("figures/scratch/ndcg_analysis_fixed.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/ndcg_analysis_fixed.png")
