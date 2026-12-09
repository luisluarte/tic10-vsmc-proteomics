import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

print("="*80)
print("PHASE 7: SNR DIFFUSION (SIGNAL PURITY RANKING)")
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
Y_masked_abs = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked_abs[:, col] = np.abs(Y_obs)
    Y_masked[target, col] = 0.0
    Y_masked_abs[target, col] = 0.0

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_rw = W.dot(sp.diags(1.0 / cs)).tocsr()

best_v19 = -1
best_v19_ext = -1

for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked.copy()
    Y_curr_abs = Y_masked_abs.copy()
    
    for _ in range(15): 
        Y_curr = Y_masked + a * M_rw.dot(Y_curr)
        Y_curr_abs = Y_masked_abs + a * M_rw.dot(Y_curr_abs)
    
    # Calculate SNR (Signal Purity)
    preds_raw = Y_curr[active_idx, np.arange(len(active_idx))]
    preds_abs = Y_curr_abs[active_idx, np.arange(len(active_idx))]
    
    # Avoid division by zero
    preds_snr = preds_raw / (preds_abs + 1e-8)
    
    sc, _ = spearmanr(preds_snr, y_target)
    
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds_snr[ext_mask], y_target[ext_mask])
    
    if sc > best_v19:
        best_v19 = sc
        best_v19_ext = sc_ext

print(f"[V19] SNR Diffusion (Signal Purity)     : Spearman = {best_v19:.4f} | Extreme = {best_v19_ext:.4f}")

# Variant 20: T-statistic Diffusion (Purity * sqrt(Magnitude))
# Purity alone might over-rank nodes with tiny, pure signals. 
# Let's weight it by the sqrt of the absolute diffused signal!
best_v20 = -1
best_v20_ext = -1
for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked.copy()
    Y_curr_abs = Y_masked_abs.copy()
    for _ in range(15): 
        Y_curr = Y_masked + a * M_rw.dot(Y_curr)
        Y_curr_abs = Y_masked_abs + a * M_rw.dot(Y_curr_abs)
    
    preds_raw = Y_curr[active_idx, np.arange(len(active_idx))]
    preds_abs = Y_curr_abs[active_idx, np.arange(len(active_idx))]
    preds_t = (preds_raw / (preds_abs + 1e-8)) * np.sqrt(preds_abs)
    
    sc, _ = spearmanr(preds_t, y_target)
    ext_mask = np.abs(y_target) >= 1.0
    sc_ext, _ = spearmanr(preds_t[ext_mask], y_target[ext_mask])
    
    if sc > best_v20:
        best_v20 = sc
        best_v20_ext = sc_ext

print(f"[V20] T-Statistic Diffusion             : Spearman = {best_v20:.4f} | Extreme = {best_v20_ext:.4f}")

