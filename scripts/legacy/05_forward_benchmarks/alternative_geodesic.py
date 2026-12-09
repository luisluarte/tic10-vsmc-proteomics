import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

print("="*80)
print("PHASE 10: GEODESIC SIGNAL DECAY (WEIGHTED SHORTEST PATH)")
print("="*80)

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map: Y_obs[i] = logfc_map[n]
active_idx = np.where(Y_obs != 0)[0]
y_target = Y_obs[active_idx]

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]

costs = -np.log(himp_net["theta"].values + 1e-12)
W_cost = sp.coo_matrix((costs, (i_idx, j_idx)), shape=(N, N)).tocsr()

print("Calculating Geodesic Distances (Weighted All-Pairs Shortest Path)...")
D_geodesic = shortest_path(W_cost, method='auto', directed=True)

unreachable = np.isinf(D_geodesic)
D_geodesic[unreachable] = 99999.0

best_sc, best_ext, best_gamma = 0, 0, 0
for gamma in np.linspace(0.01, 2.0, 20):
    W_decay = np.exp(-gamma * D_geodesic)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    W_decay_norm = W_decay / rs[:, None]
    
    Y_pred = W_decay_norm.dot(Y_masked)
    preds = Y_pred[active_idx, np.arange(len(active_idx))]
    if np.std(preds) == 0: continue
    sc, _ = spearmanr(preds, y_target)
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds[ext_mask], y_target[ext_mask])
    
    if sc > best_sc:
        best_sc, best_ext, best_gamma = sc, sc_ext, gamma

print(f"[V27] Geodesic Exponential Decay          : Spearman = {best_sc:.4f} | Extreme = {best_ext:.4f} (Gamma = {best_gamma:.2f})")

from scipy.linalg import eigh
W_coo = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N))
W_dense = W_coo.toarray()
W_dense = (W_dense + W_dense.T) / 2.0
evals, evecs = eigh(W_dense)
max_e = np.max(np.abs(evals))
evals_norm = evals / (max_e + 1e-8)
evals_dir = evals_norm / (1.0 + evals_norm)
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

print("Calculating Deconvolved Geodesic Distances...")
costs_dir = -np.log(W_dir + 1e-12)
D_dir_geo = shortest_path(sp.csr_matrix(costs_dir), method='auto', directed=True)
D_dir_geo[np.isinf(D_dir_geo)] = 99999.0

best_sc_dir, best_ext_dir = 0, 0
for gamma in np.linspace(0.01, 2.0, 20):
    W_decay = np.exp(-gamma * D_dir_geo)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    W_decay_norm = W_decay / rs[:, None]
    
    Y_pred = W_decay_norm.dot(Y_masked)
    preds = Y_pred[active_idx, np.arange(len(active_idx))]
    if np.std(preds) == 0: continue
    sc, _ = spearmanr(preds, y_target)
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds[ext_mask], y_target[ext_mask])
    
    if sc > best_sc_dir:
        best_sc_dir, best_ext_dir = sc, sc_ext

print(f"[V28] Deconvolved Geodesic Decay          : Spearman = {best_sc_dir:.4f} | Extreme = {best_ext_dir:.4f}")
