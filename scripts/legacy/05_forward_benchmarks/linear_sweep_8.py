import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

print("="*80)
print("PHASE 8: TOPOLOGICAL SPARSIFICATION (k-NN & THRESHOLDING)")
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

i_idx = np.array([node_idx[u] for u in himp_net["ProtA"]])
j_idx = np.array([node_idx[v] for v in himp_net["ProtB"]])
data = himp_net["theta"].values

W_coo = sp.coo_matrix((data, (i_idx, j_idx)), shape=(N, N))
W_csr = W_coo.tocsr()

def get_spearman(W_matrix, alpha=0.315):
    cs = np.array(W_matrix.sum(axis=0)).flatten()
    cs[cs == 0] = 1
    M = W_matrix.dot(sp.diags(1.0 / cs)).tocsr()
    
    Y_curr = Y_masked.copy()
    for _ in range(15):
        Y_curr = Y_masked + alpha * M.dot(Y_curr)
    
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    if np.std(preds) == 0: return 0.0, 0.0
    sc, _ = spearmanr(preds, y_target)
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds[ext_mask], y_target[ext_mask])
    return sc, sc_ext

print("Original Network Edges:", W_coo.nnz)

thresholds = [np.percentile(data, p) for p in [50, 75, 90, 95, 99]]
for p, thresh in zip([50, 75, 90, 95, 99], thresholds):
    mask = data >= thresh
    W_thresh = sp.coo_matrix((data[mask], (i_idx[mask], j_idx[mask])), shape=(N, N)).tocsr()
    
    best_sc, best_ext = 0, 0
    for a in np.linspace(0.1, 0.9, 5):
        sc, sc_ext = get_spearman(W_thresh, alpha=a)
        if sc > best_sc:
            best_sc, best_ext = sc, sc_ext
            
    print(f"[V21] Sparse Threshold (Top {100-p:2d}%) | Edges: {W_thresh.nnz:6d} | Spearman: {best_sc:.4f} | Extreme: {best_ext:.4f}")

for K in [100, 50, 20, 10, 5]:
    knn_data, knn_indices, knn_indptr = [], [], [0]
    for i in range(N):
        start = W_csr.indptr[i]
        end = W_csr.indptr[i+1]
        row_data = W_csr.data[start:end]
        row_indices = W_csr.indices[start:end]
        
        if len(row_data) > K:
            top_k = np.argpartition(row_data, -K)[-K:]
            knn_data.extend(row_data[top_k])
            knn_indices.extend(row_indices[top_k])
        else:
            knn_data.extend(row_data)
            knn_indices.extend(row_indices)
        knn_indptr.append(len(knn_data))
        
    W_knn = sp.csr_matrix((knn_data, knn_indices, knn_indptr), shape=(N, N))
    
    best_sc, best_ext = 0, 0
    for a in np.linspace(0.1, 0.9, 5):
        sc, sc_ext = get_spearman(W_knn, alpha=a)
        if sc > best_sc:
            best_sc, best_ext = sc, sc_ext
            
    print(f"[V22] k-NN Sparser Graph (k={K:3d})  | Edges: {W_knn.nnz:6d} | Spearman: {best_sc:.4f} | Extreme: {best_ext:.4f}")
