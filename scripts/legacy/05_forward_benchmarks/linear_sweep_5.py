import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

print("="*80)
print("PHASE 5: GENERALIZED LINEAR GRAPH FILTER (DUAL-CHANNEL + MULTI-HOP)")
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

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_rw = W.dot(sp.diags(1.0 / cs)).tocsr()

# Separate Positive and Negative Signals
Y_pos = np.maximum(Y_obs, 0)
Y_neg = np.minimum(Y_obs, 0)

Y_masked = np.zeros((N, len(active_idx)))
Y_masked_pos = np.zeros((N, len(active_idx)))
Y_masked_neg = np.zeros((N, len(active_idx)))

for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked_pos[:, col] = Y_pos
    Y_masked_neg[:, col] = Y_neg
    Y_masked[target, col] = 0.0
    Y_masked_pos[target, col] = 0.0
    Y_masked_neg[target, col] = 0.0

# 1. Standard Diffusion (Alpha=0.315)
Y_curr = Y_masked.copy()
for _ in range(15): Y_curr = Y_masked + 0.315 * M_rw.dot(Y_curr)
F_base = Y_curr[active_idx, np.arange(len(active_idx))]

# 2. Dual-Channel Diffusion (Alpha=0.315)
Y_curr_pos = Y_masked_pos.copy()
Y_curr_neg = Y_masked_neg.copy()
for _ in range(15):
    Y_curr_pos = Y_masked_pos + 0.315 * M_rw.dot(Y_curr_pos)
    Y_curr_neg = Y_masked_neg + 0.315 * M_rw.dot(Y_curr_neg)
F_pos = Y_curr_pos[active_idx, np.arange(len(active_idx))]
F_neg = Y_curr_neg[active_idx, np.arange(len(active_idx))]

# 3. High-Frequency / Local Diffusion (Multi-hop powers)
F_hop1 = M_rw.dot(Y_masked)[active_idx, np.arange(len(active_idx))]
F_hop2 = M_rw.dot(M_rw).dot(Y_masked)[active_idx, np.arange(len(active_idx))]

# Compile the Linear Features
X_features = np.column_stack([
    F_base,       # Standard Katz diffusion
    F_pos,        # Diffused Positive signals
    F_neg,        # Diffused Negative signals
    F_hop1,       # 1-hop local neighborhood
    F_hop2        # 2-hop local neighborhood
])

# Use K-Fold to fit a purely linear combination of these linear diffusion paths
kf = KFold(n_splits=5, shuffle=True, random_state=42)
preds = np.zeros(len(active_idx))

for train_idx, test_idx in kf.split(X_features):
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    ridge.fit(X_features[train_idx], y_target[train_idx])
    preds[test_idx] = ridge.predict(X_features[test_idx])

sc, _ = spearmanr(preds, y_target)
ext_mask = np.abs(y_target) >= 1.0
sc_ext, _ = spearmanr(preds[ext_mask], y_target[ext_mask])

print(f"[V15] Generalized Linear Graph Filter   : Spearman = {sc:.4f}")
print(f"      -> Extreme Nodes Spearman         : {sc_ext:.4f}")

# What if we include Node Degree as a bias term in the linear model?
X_features_with_bias = np.column_stack([
    X_features,
    np.log1p(cs[active_idx]) # Log degree
])

preds_bias = np.zeros(len(active_idx))
for train_idx, test_idx in kf.split(X_features_with_bias):
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    ridge.fit(X_features_with_bias[train_idx], y_target[train_idx])
    preds_bias[test_idx] = ridge.predict(X_features_with_bias[test_idx])

sc_b, _ = spearmanr(preds_bias, y_target)
sc_ext_b, _ = spearmanr(preds_bias[ext_mask], y_target[ext_mask])

print(f"\n[V16] GLGF + Degree Bias                 : Spearman = {sc_b:.4f}")
print(f"      -> Extreme Nodes Spearman         : {sc_ext_b:.4f}")

