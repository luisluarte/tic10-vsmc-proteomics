import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

print("="*80)
print("PHASE 1: EVALUATING UNDIRECTED LINEAR DIFFUSION VARIANTS")
print("="*80)

# Load data
himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map:
        Y_obs[i] = logfc_map[n]

active_idx = np.where(Y_obs != 0)[0]
Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

def evaluate_M(M_matrix, alpha=0.315, steps=15, shift=False):
    Y_curr = Y_masked.copy()
    if shift:
        # Standard PageRank formulation: y = (1-a)y0 + aMy
        for _ in range(steps):
            Y_curr = (1-alpha)*Y_masked + alpha * M_matrix.dot(Y_curr)
    else:
        # Katz formulation used in HIMP: y = y0 + aMy
        for _ in range(steps):
            Y_curr = Y_masked + alpha * M_matrix.dot(Y_curr)
            
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    obs = Y_obs[active_idx]
    
    # Avoid NaN if predictions are perfectly 0
    if np.std(preds) == 0:
        return 0.0, preds
        
    corr, _ = spearmanr(preds, obs)
    return corr, preds

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()

# ---------------------------------------------------------
# VARIANT 1: Baseline Asymmetric Random Walk (Katz)
# ---------------------------------------------------------
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_rw = W.dot(sp.diags(1.0 / cs)).tocsr()
score_v1, _ = evaluate_M(M_rw, alpha=0.315, shift=False)
print(f"[V1] Baseline Asymmetric (Katz, a=0.315)    : Spearman = {score_v1:.4f}")

# ---------------------------------------------------------
# VARIANT 2: Baseline Asymmetric Random Walk (PageRank)
# ---------------------------------------------------------
score_v2, _ = evaluate_M(M_rw, alpha=0.85, shift=True)
print(f"[V2] Baseline PageRank (a=0.85)             : Spearman = {score_v2:.4f}")

# ---------------------------------------------------------
# VARIANT 3: Symmetric Normalized Laplacian
# M = D^-0.5 W D^-0.5
# ---------------------------------------------------------
rs = np.array(W.sum(axis=1)).flatten()
cs = np.array(W.sum(axis=0)).flatten()
rs[rs == 0] = 1
cs[cs == 0] = 1
D_r_inv_sqrt = sp.diags(1.0 / np.sqrt(rs))
D_c_inv_sqrt = sp.diags(1.0 / np.sqrt(cs))
M_sym = D_r_inv_sqrt.dot(W).dot(D_c_inv_sqrt).tocsr()

score_v3, _ = evaluate_M(M_sym, alpha=0.315, shift=False)
print(f"[V3] Symmetric Normalized (Katz, a=0.315)   : Spearman = {score_v3:.4f}")

# ---------------------------------------------------------
# VARIANT 4: Multi-hop Polynomial (M + M^2)
# ---------------------------------------------------------
M_rw_2 = M_rw.dot(M_rw)
M_poly = (0.7 * M_rw + 0.3 * M_rw_2).tocsr()
score_v4, _ = evaluate_M(M_poly, alpha=0.315, shift=False)
print(f"[V4] Polynomial Filter (M + M^2)            : Spearman = {score_v4:.4f}")

# ---------------------------------------------------------
# VARIANT 5: Optimize Alpha for Spearman (Sweep)
# ---------------------------------------------------------
best_alpha = 0
best_score = -1
for a in np.linspace(0.05, 0.95, 20):
    sc, _ = evaluate_M(M_sym, alpha=a, shift=True) # PageRank style on Symmetric
    if sc > best_score:
        best_score = sc
        best_alpha = a
print(f"[V5] Alpha-Sweep Symmetric PageRank         : Spearman = {best_score:.4f} (Alpha={best_alpha:.2f})")
