import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

print("="*80)
print("PHASE 3: HUB-BIAS CORRECTION & HEAT DIFFUSION")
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

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_rw = W.dot(sp.diags(1.0 / cs)).tocsr()

# Calculate Stationary Distribution (PageRank centrality of the unweighted/weighted graph)
# Since M_rw is column-stochastic, its principal eigenvector is the stationary distribution
print("Calculating Stationary Distribution for Hub Bias Correction...")
pi = np.ones(N) / N
for _ in range(50):
    pi = M_rw.dot(pi)
pi_active = pi[active_idx]

def evaluate_M(M_matrix, alpha=0.315, steps=15, bias_correction=False):
    Y_curr = Y_masked.copy()
    for _ in range(steps):
        Y_curr = (1-alpha)*Y_masked + alpha * M_matrix.dot(Y_curr)
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    
    if bias_correction:
        # Divide by stationary distribution to penalize hubs
        preds = preds / (pi_active + 1e-8)
        
    obs = Y_obs[active_idx]
    if np.std(preds) == 0: return 0.0
    corr, _ = spearmanr(preds, obs)
    return corr

# Variant 9: PageRank with Hub-Bias Correction
best_v9 = 0
for a in np.linspace(0.1, 0.9, 10):
    sc = evaluate_M(M_rw, alpha=a, bias_correction=True)
    if sc > best_v9: best_v9 = sc
print(f"[V9] PageRank + Hub Bias Normalization      : Spearman = {best_v9:.4f}")

# Variant 10: Graph Heat Diffusion (Exponential Kernel)
# H(t) = I - tL + t^2 L^2 / 2 - ...
# We approximate by propagating: Y(t) = Y(0) - dt * L * Y(t-1)
# L = I - M_sym
rs = np.array(W.sum(axis=1)).flatten()
cs = np.array(W.sum(axis=0)).flatten()
rs[rs == 0] = 1; cs[cs == 0] = 1
D_r_inv_sqrt = sp.diags(1.0 / np.sqrt(rs))
D_c_inv_sqrt = sp.diags(1.0 / np.sqrt(cs))
M_sym = D_r_inv_sqrt.dot(W).dot(D_c_inv_sqrt).tocsr()

L_sym = sp.eye(N) - M_sym

best_v10 = 0
for t in [0.5, 1.0, 2.0, 5.0, 10.0]:
    # Approximating heat diffusion
    Y_curr = Y_masked.copy()
    dt = t / 20.0
    for _ in range(20):
        Y_curr = Y_curr - dt * L_sym.dot(Y_curr)
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    obs = Y_obs[active_idx]
    sc, _ = spearmanr(preds, obs)
    if sc > best_v10: best_v10 = sc
print(f"[V10] Graph Heat Equation (Exp Kernel)      : Spearman = {best_v10:.4f}")

# Variant 11: Degree-Weighted Initial State
# Instead of Y_masked, we multiply Y_masked by the inverse degree before diffusion, then scale back!
Y_masked_weighted = sp.diags(1.0 / (cs + 1e-8)).dot(Y_masked)
best_v11 = 0
for a in np.linspace(0.1, 0.9, 10):
    Y_curr = Y_masked_weighted.copy()
    for _ in range(15):
        Y_curr = (1-a)*Y_masked_weighted + a * M_rw.dot(Y_curr)
    # Scale back
    Y_curr = sp.diags(cs).dot(Y_curr)
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    obs = Y_obs[active_idx]
    sc, _ = spearmanr(preds, obs)
    if sc > best_v11: best_v11 = sc
print(f"[V11] Degree-Weighted Input/Output Phase    : Spearman = {best_v11:.4f}")

# Variant 12: Absolute Max Pooling Propagation
# Instead of summing incoming signals, we take the MAX magnitude signal (simulating dominant pathways)
# Cannot easily matrix-multiply for max, so we fall back to standard with L1 normalization
print("[V12] Testing Robust Extremes Spearman...")
Y_curr = Y_masked.copy()
for _ in range(15): Y_curr = Y_masked + 0.315 * M_rw.dot(Y_curr)
preds = Y_curr[active_idx, np.arange(len(active_idx))]
obs = Y_obs[active_idx]

# Check spearman specifically on highly perturbed nodes
extreme_mask = np.abs(obs) >= 1.0
sc_ext, _ = spearmanr(preds[extreme_mask], obs[extreme_mask])
print(f"      -> Baseline Spearman on Extreme Nodes : {sc_ext:.4f} (N={np.sum(extreme_mask)})")
