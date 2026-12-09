import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr, rankdata

print("="*80)
print("PHASE 6: RANK-TRANSFORMED LINEAR DIFFUSION (COPULA DIFFUSION)")
print("="*80)

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map:
        Y_obs[i] = logfc_map[n]

active_idx = np.where(Y_obs != 0)[0]
y_target = Y_obs[active_idx]

# Transform to signed fractional ranks!
# We want the highest positive value to be +1, the lowest negative to be -1, and 0 to be 0.
active_vals = Y_obs[active_idx]
pos_mask = active_vals > 0
neg_mask = active_vals < 0

Y_rank = np.zeros(N)
if np.sum(pos_mask) > 0:
    ranks_pos = rankdata(active_vals[pos_mask])
    Y_rank[active_idx[pos_mask]] = ranks_pos / np.max(ranks_pos)
if np.sum(neg_mask) > 0:
    # rankdata on negatives: -10 is smaller than -1. 
    # rankdata([-10, -1]) -> [1, 2]. We want -10 to be -1.0, -1 to be near 0.
    ranks_neg = rankdata(active_vals[neg_mask])
    # The smallest negative gets lowest rank (e.g. 1), which we want to map to -1.0
    Y_rank[active_idx[neg_mask]] = (ranks_neg / np.max(ranks_neg)) - 1.0 - (1.0/np.max(ranks_neg))

# Re-center negatives slightly to perfectly align with -1 to 0
if np.sum(neg_mask) > 0:
    Y_rank[active_idx[neg_mask]] = (ranks_neg / np.max(ranks_neg)) - 1.0

Y_masked_rank = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked_rank[:, col] = Y_rank
    Y_masked_rank[target, col] = 0.0

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_rw = W.dot(sp.diags(1.0 / cs)).tocsr()

best_v17 = -1
best_v17_ext = -1

for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked_rank.copy()
    for _ in range(15): 
        Y_curr = Y_masked_rank + a * M_rw.dot(Y_curr)
    
    preds_rank = Y_curr[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds_rank, y_target)
    
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds_rank[ext_mask], y_target[ext_mask])
    
    if sc > best_v17:
        best_v17 = sc
        best_v17_ext = sc_ext

print(f"[V17] Rank-Transformed Linear Diffusion : Spearman = {best_v17:.4f} | Extreme = {best_v17_ext:.4f}")

# What about quantile transformation (Gaussian Copula)?
from scipy.stats import norm
Y_gauss = np.zeros(N)
if np.sum(pos_mask) > 0:
    # uniform [0, 1] -> norm.ppf
    u_pos = (rankdata(active_vals[pos_mask]) - 0.5) / np.sum(pos_mask)
    Y_gauss[active_idx[pos_mask]] = norm.ppf(u_pos)
if np.sum(neg_mask) > 0:
    u_neg = (rankdata(active_vals[neg_mask]) - 0.5) / np.sum(neg_mask)
    Y_gauss[active_idx[neg_mask]] = norm.ppf(u_neg) # this will be negative

Y_masked_gauss = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked_gauss[:, col] = Y_gauss
    Y_masked_gauss[target, col] = 0.0

best_v18 = -1
for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked_gauss.copy()
    for _ in range(15): 
        Y_curr = Y_masked_gauss + a * M_rw.dot(Y_curr)
    
    preds_gauss = Y_curr[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds_gauss, y_target)
    if sc > best_v18:
        best_v18 = sc
print(f"[V18] Gaussian Copula Linear Diffusion  : Spearman = {best_v18:.4f}")

