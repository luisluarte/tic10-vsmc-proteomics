import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import ndcg_score

print("="*80)
print("COMPUTING PRECISION-WEIGHTED NDCG (\u03c0-NDCG)")
print("="*80)

# 1. Load Data & Calculate True Relevance (pi-score)
de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
# Use adj.P.Val for precision weighting. Add tiny epsilon to prevent log(0)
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

# Split true relevance into Up and Down targets
rel_up = np.zeros(len(active_idx))
rel_down = np.zeros(len(active_idx))

rel_up[y_target > 0] = pi_target[y_target > 0]
rel_down[y_target < 0] = pi_target[y_target < 0]

# Helper to calculate Bi-directional NDCG
def calculate_bi_ndcg(preds):
    if np.std(preds) == 0: return 0.0
    
    # ndcg_score expects shape (n_samples, n_labels)
    # For UP: we want predictions descending, so we pass preds directly
    score_up = ndcg_score([rel_up], [preds])
    
    # For DOWN: we want predictions ascending. ndcg_score sorts scores descending.
    # So we pass -preds so that the lowest predictions get ranked at the top.
    score_down = ndcg_score([rel_down], [-preds])
    
    return (score_up + score_down) / 2.0

# -------------------------------------------------------------------------
# MODEL 1: STANDARD LINEAR DIFFUSION BASELINE (Katz)
# -------------------------------------------------------------------------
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

Y_curr = Y_masked.copy()
for _ in range(15):
    Y_curr = Y_masked + 0.315 * M_base.dot(Y_curr)
preds_base = Y_curr[active_idx, np.arange(len(active_idx))]

base_ndcg = calculate_bi_ndcg(preds_base)
print(f"1. Standard Linear Diffusion (Baseline)  : \u03c0-NDCG = {base_ndcg:.4f}")

# -------------------------------------------------------------------------
# MODEL 2: DECONVOLVED GEODESIC DECAY (Our Ultimate Model)
# -------------------------------------------------------------------------
from scipy.linalg import eigh
W_dense = W.toarray()
W_dense = (W_dense + W_dense.T) / 2.0
evals, evecs = eigh(W_dense)
max_e = np.max(np.abs(evals))
evals_norm = evals / (max_e + 1e-8)
evals_dir = evals_norm / (1.0 + evals_norm)
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

costs_dir = -np.log(W_dir + 1e-12)
D_dir_geo = shortest_path(sp.csr_matrix(costs_dir), method='auto', directed=True)
D_dir_geo[np.isinf(D_dir_geo)] = 99999.0

# Using the optimal gamma = 1.48 we found earlier
W_decay = np.exp(-1.48 * D_dir_geo)
np.fill_diagonal(W_decay, 0)
rs = W_decay.sum(axis=1)
rs[rs == 0] = 1
W_decay_norm = W_decay / rs[:, None]

Y_pred_geo = W_decay_norm.dot(Y_masked)
preds_geo = Y_pred_geo[active_idx, np.arange(len(active_idx))]

geo_ndcg = calculate_bi_ndcg(preds_geo)
print(f"2. Deconvolved Geodesic Decay (New!)   : \u03c0-NDCG = {geo_ndcg:.4f}")

