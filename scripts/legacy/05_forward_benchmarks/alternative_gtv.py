import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
import time

print("="*80)
print("PHASE 11: GRAPH TOTAL VARIATION (L1) & PERONA-MALIK DIFFUSION")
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
N_active = len(active_idx)

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

i_idx = np.array([node_idx[u] for u in himp_net["ProtA"]])
j_idx = np.array([node_idx[v] for v in himp_net["ProtB"]])
data = himp_net["theta"].values

W_coo = sp.coo_matrix((data, (i_idx, j_idx)), shape=(N, N))
W_csr = W_coo.tocsr()
cs = np.array(W_csr.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_base = W_csr.dot(sp.diags(1.0 / cs)).tocsr()

print("Computing strict LOOCV baseline gradients...")
Y_base = Y_masked.copy()
for _ in range(15):
    Y_base = Y_masked + 0.315 * M_base.dot(Y_base)

def evaluate_dynamic_diffusion(beta=1.0, method='perona-malik', steps=15, alpha=0.315):
    preds = np.zeros(N_active)
    
    # Pre-extract COO arrays for speed
    rows = W_coo.row
    cols = W_coo.col
    vals = W_coo.data
    
    t0 = time.time()
    for k in range(N_active):
        target = active_idx[k]
        
        # Calculate gradients for this specific LOOCV fold
        y_b = Y_base[:, k]
        diffs = np.abs(y_b[rows] - y_b[cols])
        
        if method == 'perona-malik':
            # Exponential decay on gradient (preserves sharp boundaries)
            new_vals = vals * np.exp(-beta * (diffs**2))
        elif method == 'irls-l1':
            # Iteratively Reweighted Least Squares for L1 Total Variation
            new_vals = vals / (diffs + beta)
            
        # Build new sparse matrix
        W_new = sp.coo_matrix((new_vals, (rows, cols)), shape=(N, N)).tocsr()
        
        # Row normalize
        cs_new = np.array(W_new.sum(axis=0)).flatten()
        cs_new[cs_new == 0] = 1
        M_new = W_new.dot(sp.diags(1.0 / cs_new)).tocsr()
        
        # Diffuse single column
        y_curr = Y_masked[:, k]
        for _ in range(steps):
            y_curr = Y_masked[:, k] + alpha * M_new.dot(y_curr)
            
        preds[k] = y_curr[target]
        
    t1 = time.time()
    
    if np.std(preds) == 0: return 0.0, 0.0
    sc, _ = spearmanr(preds, y_target)
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds[ext_mask], y_target[ext_mask])
    
    return sc, sc_ext

print("Evaluating Perona-Malik Non-Linear Diffusion...")
best_pm_sc, best_pm_ext = 0, 0
for b in [0.1, 0.5, 1.0, 5.0, 10.0]:
    sc, ext = evaluate_dynamic_diffusion(beta=b, method='perona-malik')
    if sc > best_pm_sc: best_pm_sc, best_pm_ext = sc, ext
    print(f"  Beta = {b:4.1f} | Global: {sc:.4f} | Extreme: {ext:.4f}")
print(f"[V29] Perona-Malik Diffusion            : Spearman = {best_pm_sc:.4f} | Extreme = {best_pm_ext:.4f}")

print("\nEvaluating Graph Total Variation (IRLS L1)...")
best_l1_sc, best_l1_ext = 0, 0
for e in [1.0, 0.5, 0.1, 0.01]:
    sc, ext = evaluate_dynamic_diffusion(beta=e, method='irls-l1') # beta acts as epsilon here
    if sc > best_l1_sc: best_l1_sc, best_l1_ext = sc, ext
    print(f"  Epsilon = {e:4.2f} | Global: {sc:.4f} | Extreme: {ext:.4f}")
print(f"[V30] Graph Total Variation (L1)        : Spearman = {best_l1_sc:.4f} | Extreme = {best_l1_ext:.4f}")

