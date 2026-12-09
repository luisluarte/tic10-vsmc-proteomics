import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
import requests
import io

print("="*80)
print("PHASE 2: DIRECTED & SIGNED LINEAR DIFFUSION")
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
Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

def evaluate_M(M_matrix, alpha=0.315, steps=20, shift=False):
    Y_curr = Y_masked.copy()
    if shift:
        for _ in range(steps):
            Y_curr = (1-alpha)*Y_masked + alpha * M_matrix.dot(Y_curr)
    else:
        for _ in range(steps):
            Y_curr = Y_masked + alpha * M_matrix.dot(Y_curr)
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    obs = Y_obs[active_idx]
    if np.std(preds) == 0: return 0.0
    corr, _ = spearmanr(preds, obs)
    return corr

print("Fetching OmniPath Directed/Signed Network...")
url = "https://omnipathdb.org/interactions?datasets=omnipath&genesymbols=1"
response = requests.get(url)
op_df = pd.read_csv(io.StringIO(response.text), sep="\t")

op_df = op_df[(op_df["source_genesymbol"].isin(nodes)) & (op_df["target_genesymbol"].isin(nodes))]
print(f"Found {len(op_df)} directed edges among our active network nodes.")

i_idx_dir = [node_idx[u] for u in op_df["source_genesymbol"]]
j_idx_dir = [node_idx[v] for v in op_df["target_genesymbol"]]
W_dir = sp.coo_matrix((np.ones(len(op_df)), (i_idx_dir, j_idx_dir)), shape=(N, N)).tocsr()
cs_dir = np.array(W_dir.sum(axis=0)).flatten()
cs_dir[cs_dir == 0] = 1
M_dir = W_dir.dot(sp.diags(1.0 / cs_dir)).tocsr()

best_v6 = 0
for a in np.linspace(0.1, 0.9, 10):
    sc = evaluate_M(M_dir, alpha=a)
    if sc > best_v6: best_v6 = sc
print(f"[V6] Directed Unweighted Diffusion        : Spearman = {best_v6:.4f}")

signs = np.ones(len(op_df))
for idx, row in enumerate(op_df.itertuples()):
    if row.is_stimulation and not row.is_inhibition:
        signs[idx] = 1.0
    elif row.is_inhibition and not row.is_stimulation:
        signs[idx] = -1.0
    elif row.is_stimulation and row.is_inhibition:
        signs[idx] = 0.0 
    else:
        signs[idx] = 0.1 

W_signed = sp.coo_matrix((signs, (i_idx_dir, j_idx_dir)), shape=(N, N)).tocsr()
cs_abs = np.array(np.abs(W_signed).sum(axis=0)).flatten()
cs_abs[cs_abs == 0] = 1
M_signed = W_signed.dot(sp.diags(1.0 / cs_abs)).tocsr()

best_v7 = 0
for a in np.linspace(0.1, 0.9, 10):
    sc = evaluate_M(M_signed, alpha=a)
    if sc > best_v7: best_v7 = sc
print(f"[V7] Signed Directed Diffusion            : Spearman = {best_v7:.4f}")

himp_i = [node_idx[u] for u in himp_net["ProtA"]]
himp_j = [node_idx[v] for v in himp_net["ProtB"]]
W_himp = sp.coo_matrix((himp_net["theta"], (himp_i, himp_j)), shape=(N, N)).toarray()
W_sign_dense = W_signed.toarray()
mask = W_sign_dense != 0
W_hybrid = W_himp.copy()
W_hybrid[mask] = W_sign_dense[mask] * W_himp[mask] 

W_hybrid = sp.csr_matrix(W_hybrid)
cs_hyb = np.array(np.abs(W_hybrid).sum(axis=0)).flatten()
cs_hyb[cs_hyb == 0] = 1
M_hybrid = W_hybrid.dot(sp.diags(1.0 / cs_hyb)).tocsr()

best_v8 = 0
for a in np.linspace(0.1, 0.9, 10):
    sc = evaluate_M(M_hybrid, alpha=a)
    if sc > best_v8: best_v8 = sc
print(f"[V8] Hybrid Signed-HIMP Diffusion         : Spearman = {best_v8:.4f}")
