import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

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

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M = W.dot(sp.diags(1.0 / cs)).tocsr()

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

best_v26 = 0
for a in np.linspace(0.1, 0.9, 10):
    # Reverse Diffusion / High-Pass: Y_pred = (I - aM) Y_masked
    Y_pred = Y_masked - a * M.dot(Y_masked)
    preds = Y_pred[active_idx, np.arange(len(active_idx))]
    sc, _ = spearmanr(preds, y_target)
    if sc > best_v26: best_v26 = sc
    
print(f"[V26] Inverse Diffusion (High-Pass) : Spearman = {best_v26:.4f}")
