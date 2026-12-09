import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import KFold

print("="*80)
print("PHASE 4: SGC (SIMPLE GRAPH CONVOLUTION) - LINEAR FEATURE DIFFUSION")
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

rs = np.array(W.sum(axis=1)).flatten()
cs = np.array(W.sum(axis=0)).flatten()
rs[rs == 0] = 1; cs[cs == 0] = 1
D_r_inv_sqrt = sp.diags(1.0 / np.sqrt(rs))
D_c_inv_sqrt = sp.diags(1.0 / np.sqrt(cs))
M_sym = D_r_inv_sqrt.dot(W).dot(D_c_inv_sqrt).tocsr()

# Generate Laplacian Eigenmaps as node features
print("Generating Laplacian Eigenmaps (d=64)...")
from scipy.sparse.linalg import eigsh
L_sym = sp.eye(N) - M_sym
eigenvalues, eigenvectors = eigsh(L_sym, k=65, which="SM")
X_feat = eigenvectors[:, 1:] # Drop the 0 eigenvalue

# Feature Diffusion (SGC)
# X_k = M^K X
print("Diffusing Features (SGC K=1, 2, 3, 4, 5)...")
X_diffused = {0: X_feat}
X_curr = X_feat
for k in range(1, 6):
    X_curr = M_sym.dot(X_curr)
    X_diffused[k] = X_curr

# Evaluate using Ridge Regression (OOB 5-fold CV to prevent overfitting)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for k in range(6):
    X_train = X_diffused[k][active_idx]
    preds = np.zeros(len(active_idx))
    
    for train_idx, test_idx in kf.split(X_train):
        ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
        ridge.fit(X_train[train_idx], y_target[train_idx])
        preds[test_idx] = ridge.predict(X_train[test_idx])
        
    sc, _ = spearmanr(preds, y_target)
    sc_ext, _ = spearmanr(preds[np.abs(y_target) >= 1.0], y_target[np.abs(y_target) >= 1.0])
    
    print(f"[V13.K{k}] SGC Feature Diffusion (K={k})    : Spearman = {sc:.4f} | Extreme Spearman = {sc_ext:.4f}")

# What if we concatenate all hops? (MixHop Linear)
print("\n[V14] MixHop Linear (Concat K=0,1,2,3)...")
X_mix = np.hstack([X_diffused[0], X_diffused[1], X_diffused[2], X_diffused[3]])
X_mix_train = X_mix[active_idx]
preds_mix = np.zeros(len(active_idx))
for train_idx, test_idx in kf.split(X_mix_train):
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 10))
    ridge.fit(X_mix_train[train_idx], y_target[train_idx])
    preds_mix[test_idx] = ridge.predict(X_mix_train[test_idx])
sc_mix, _ = spearmanr(preds_mix, y_target)
sc_mix_ext, _ = spearmanr(preds_mix[np.abs(y_target) >= 1.0], y_target[np.abs(y_target) >= 1.0])
print(f"      -> MixHop Spearman                : {sc_mix:.4f} | Extreme Spearman = {sc_mix_ext:.4f}")

