import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from scipy.linalg import eigh
import networkx as nx

print("="*80)
print("PHASE 9: ALTERNATIVES TO RANDOM WALK (DECONVOLUTION & SHORTEST PATH)")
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

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_coo = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N))
W_dense = W_coo.toarray()
W_dense = (W_dense + W_dense.T) / 2.0 # Make symmetric for eigen decomposition

# ---------------------------------------------------------
# Alternative 1: Network Deconvolution (Feizi et al. 2013)
# W_dir = W (I + W)^-1
# ---------------------------------------------------------
print("Applying Network Deconvolution to remove transitive edges...")
# Normalize W so its max eigenvalue is < 1 for series convergence
evals, evecs = eigh(W_dense)
max_e = np.max(np.abs(evals))
evals_norm = evals / (max_e + 1e-8)
# W_dir = U (diag(evals_norm / (1 + evals_norm))) U^T
evals_dir = evals_norm / (1.0 + evals_norm)
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
# Ensure non-negative and zero diagonal
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

cs_dir = W_dir.sum(axis=0)
cs_dir[cs_dir == 0] = 1
M_dir = W_dir / cs_dir

best_v23 = 0
for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked.copy()
    for _ in range(15):
        Y_curr = Y_masked + a * M_dir.dot(Y_curr)
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds, y_target)
    if sc > best_v23: best_v23 = sc
print(f"[V23] Network Deconvolution Diffusion   : Spearman = {best_v23:.4f}")

# ---------------------------------------------------------
# Alternative 2: Shortest-Path Exponential Decay (Distance-based)
# Y_pred = \sum Y_obs * exp(-gamma * distance)
# ---------------------------------------------------------
print("Computing All-Pairs Shortest Paths (Unweighted)...")
G = nx.from_scipy_sparse_array(W_coo)
# For a 2800 node graph, APSP takes a few seconds
path_lengths = dict(nx.all_pairs_shortest_path_length(G))

D_dist = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if j in path_lengths[i]:
            D_dist[i, j] = path_lengths[i][j]
        else:
            D_dist[i, j] = 999 # Disconnected

best_v24 = 0
for gamma in [0.1, 0.5, 1.0, 2.0]:
    # W_dist = exp(-gamma * D)
    W_dist = np.exp(-gamma * D_dist)
    W_dist[D_dist == 999] = 0
    np.fill_diagonal(W_dist, 0) # don"t propagate to self
    
    # We can do this without iterative loops! Just a single matrix multiplication
    # Y_pred = W_dist.dot(Y_masked)
    Y_pred_dist = W_dist.dot(Y_masked)
    
    preds = Y_pred_dist[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds, y_target)
    
    if sc > best_v24: best_v24 = sc
print(f"[V24] Shortest Path Exponential Decay   : Spearman = {best_v24:.4f}")

# What if we normalize the distance matrix? (Row-stochastic)
best_v25 = 0
for gamma in [0.1, 0.5, 1.0, 2.0]:
    W_dist = np.exp(-gamma * D_dist)
    W_dist[D_dist == 999] = 0
    np.fill_diagonal(W_dist, 0)
    
    # Row normalize so each node receives a bounded amount of signal
    rs = W_dist.sum(axis=1)
    rs[rs == 0] = 1
    W_dist_norm = W_dist / rs[:, None]
    
    Y_pred_dist = W_dist_norm.dot(Y_masked)
    preds = Y_pred_dist[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds, y_target)
    
    if sc > best_v25: best_v25 = sc
print(f"[V25] Row-Normalized SP Exponential     : Spearman = {best_v25:.4f}")

