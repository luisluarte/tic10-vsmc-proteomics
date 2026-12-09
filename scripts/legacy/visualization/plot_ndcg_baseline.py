import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ndcg_score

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

# 2. Setup Baseline Linear Diffusion (alpha=0.73)
Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_base = W.dot(sp.diags(1.0 / cs)).tocsr()

print("Running baseline diffusion...")
Y_curr = Y_masked.copy()
for _ in range(20):
    Y_curr = Y_masked + 0.73 * M_base.dot(Y_curr)
preds = Y_curr[active_idx, np.arange(len(active_idx))]

# 3. Calculate metrics for the plot
up_mask = y_target > 0
down_mask = y_target < 0

# True / Pred values for UP
y_up_true = pi_target[up_mask]
y_up_pred = preds[up_mask]
true_up_ranks = len(y_up_true) - np.argsort(np.argsort(y_up_true)) 
pred_up_ranks = len(y_up_pred) - np.argsort(np.argsort(y_up_pred))
dcg_up = y_up_true / np.log2(pred_up_ranks + 1)
idcg_up = y_up_true / np.log2(true_up_ranks + 1)

# True / Pred values for DOWN
y_down_true = pi_target[down_mask]
y_down_pred = preds[down_mask]
true_down_ranks = len(y_down_true) - np.argsort(np.argsort(y_down_true))
pred_down_ranks = np.argsort(np.argsort(y_down_pred)) + 1
dcg_down = y_down_true / np.log2(pred_down_ranks + 1)
idcg_down = y_down_true / np.log2(true_down_ranks + 1)

# Combine for Node-level plot
pi_all = np.concatenate([y_up_true, y_down_true])
dcg_all = np.concatenate([dcg_up, dcg_down])
idcg_all = np.concatenate([idcg_up, idcg_down])
# Node-level NDCG Ratio
ndcg_ratio = dcg_all / (idcg_all + 1e-12)

# Compute Rolling Threshold NDCG
thresholds = np.percentile(pi_target[pi_target > 0], np.linspace(0, 95, 20))
rolling_ndcg = []
for t in thresholds:
    t_mask = pi_target >= t
    if np.sum(t_mask) < 5: continue
    
    t_y_target = y_target[t_mask]
    t_pi_target = pi_target[t_mask]
    t_preds = preds[t_mask]
    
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

# 4. Create the Plot
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Panel A: Node-level
ax1.scatter(pi_all, ndcg_ratio, alpha=0.5, color="#00ffcc", s=15, edgecolors='none')
ax1.set_xscale("log")
ax1.set_xlabel("Node \u03c0-score (Precision-Weighted Fold Change)", fontsize=12, fontweight='bold')
ax1.set_ylabel("Node NDCG Preservation Ratio (DCG / IDCG)", fontsize=12, fontweight='bold')
ax1.set_title("Individual Node Rank Preservation", fontsize=14, fontweight='bold')
ax1.axhline(1.0, color="#ff0055", linestyle="--", linewidth=2, label="Perfect Rank Position")
ax1.grid(True, alpha=0.2)
ax1.legend()

# Panel B: Thresholded NDCG
ax2.plot(thresholds[:len(rolling_ndcg)], rolling_ndcg, marker="o", color="#ff0055", linewidth=3, markersize=8)
ax2.set_xscale("log")
ax2.set_xlabel("Minimum \u03c0-score Threshold", fontsize=12, fontweight='bold')
ax2.set_ylabel("Subset \u03c0-NDCG", fontsize=12, fontweight='bold')
ax2.set_title("Model \u03c0-NDCG on Highly-Perturbed Subsets", fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.2)

plt.suptitle("Baseline Linear Diffusion (\u03b1=0.73) NDCG Analysis", fontsize=18, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig("figures/scratch/ndcg_analysis.png", dpi=300, bbox_inches="tight")
print("Plot saved to scratch/ndcg_analysis.png")
