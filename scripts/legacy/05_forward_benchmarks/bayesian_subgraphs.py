import pandas as pd
import numpy as np
import scipy.sparse as sp
import os

try:
    import optuna
except ImportError:
    import optuna

print("="*80)
print("1. LOADING BASELINE MATRICES")
print("="*80)

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]

W = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W.sum(axis=0)).flatten()
cs[cs == 0] = 1
M = W.dot(sp.diags(1.0 / cs)).tocsr()

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map:
        Y_obs[i] = logfc_map[n]

active_idx = np.where(Y_obs != 0)[0]
print(f"Loaded network with {N} nodes and {len(active_idx)} active perturbations.")

print("\n" + "="*80)
print("2. MEASURING SIGNAL PROPAGATION & DEFINING SUBGRAPHS")
print("="*80)

# FIX: toarray() immediately so sparse multiplication doesn't blow up
Y_prop = sp.eye(N, format="csc")[:, active_idx].toarray()
for _ in range(10):
    Y_prop = Y_prop + 0.315 * M.dot(Y_prop)

propagation_scores = np.zeros(len(active_idx))
weights = np.abs(Y_obs[active_idx])

for col, target_node in enumerate(active_idx):
    arriving_signal = Y_prop[active_idx, col].copy()
    arriving_signal[col] = 0 
    propagation_scores[col] = np.sum(arriving_signal * weights)

top_k_indices = np.argsort(propagation_scores)[::-1][:5]
top_k_nodes = active_idx[top_k_indices]

print("Top 5 Master Communicators Identified:")
for k, n_idx in enumerate(top_k_nodes):
    print(f"  {k+1}. {nodes[n_idx]} (Score: {propagation_scores[top_k_indices[k]]:.4f})")

subgraphs = []
for col in top_k_indices:
    signal = Y_prop[:, col]
    threshold = np.percentile(signal[signal > 0], 99) if np.sum(signal > 0) > 0 else 0
    sg_nodes = np.where(signal >= threshold)[0]
    subgraphs.append(sg_nodes)
    print(f"    -> Subgraph size: {len(sg_nodes)} nodes")


print("\n" + "="*80)
print("3. HIERARCHICAL BAYESIAN OPTIMIZATION (HBO)")
print("="*80)

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

y_range = np.max(Y_obs) - np.min(Y_obs)

def objective(trial):
    a_g = trial.suggest_float("alpha_global", 0.10, 0.45)
    a_1 = trial.suggest_float("alpha_sg1", 0.10, 0.90)
    a_2 = trial.suggest_float("alpha_sg2", 0.10, 0.90)
    a_3 = trial.suggest_float("alpha_sg3", 0.10, 0.90)
    a_4 = trial.suggest_float("alpha_sg4", 0.10, 0.90)
    a_5 = trial.suggest_float("alpha_sg5", 0.10, 0.90)
    
    A_diag = np.full(N, a_g)
    A_diag[subgraphs[0]] = a_1
    A_diag[subgraphs[1]] = a_2
    A_diag[subgraphs[2]] = a_3
    A_diag[subgraphs[3]] = a_4
    A_diag[subgraphs[4]] = a_5
    
    A_sparse = sp.diags(A_diag)
    AM = A_sparse.dot(M)
    
    Y_curr = Y_masked.copy()
    for _ in range(15):
        Y_curr = Y_masked + AM.dot(Y_curr)
        
    preds = Y_curr[active_idx, np.arange(len(active_idx))]
    obs = Y_obs[active_idx]
    
    if np.sum(preds**2) == 0:
        return 1.0
        
    scale = np.sum(obs * preds) / np.sum(preds**2)
    cal_preds = preds * scale
    
    nrmse = np.sqrt(np.mean((obs - cal_preds)**2)) / y_range
    return nrmse

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize")

print("Executing Bayesian TPE Search Space (50 Trials)...")
study.optimize(objective, n_trials=50, show_progress_bar=False)

print("\n" + "="*80)
print("HBO COMPLETE: OPTIMAL THERMODYNAMIC CONFIGURATION")
print("="*80)
best = study.best_params
print("Optimal Global Alpha  : {:.4f}".format(best["alpha_global"]))
print("Optimal Subgraph 1    : {:.4f}".format(best["alpha_sg1"]))
print("Optimal Subgraph 2    : {:.4f}".format(best["alpha_sg2"]))
print("Optimal Subgraph 3    : {:.4f}".format(best["alpha_sg3"]))
print("Optimal Subgraph 4    : {:.4f}".format(best["alpha_sg4"]))
print("Optimal Subgraph 5    : {:.4f}".format(best["alpha_sg5"]))
print("Peak NRMSE Achieved   : {:.2f}%".format(study.best_value * 100))

A_diag = np.full(N, best["alpha_global"])
A_diag[subgraphs[0]] = best["alpha_sg1"]
A_diag[subgraphs[1]] = best["alpha_sg2"]
A_diag[subgraphs[2]] = best["alpha_sg3"]
A_diag[subgraphs[3]] = best["alpha_sg4"]
A_diag[subgraphs[4]] = best["alpha_sg5"]
A_sparse = sp.diags(A_diag)
AM = A_sparse.dot(M)

Y_curr = Y_masked.copy()
for _ in range(15):
    Y_curr = Y_masked + AM.dot(Y_curr)
preds = Y_curr[active_idx, np.arange(len(active_idx))]
obs = Y_obs[active_idx]

df_out = pd.DataFrame({"Gene": [nodes[i] for i in active_idx], "Observed": obs, "Predicted": preds})
df_out.to_csv("data/scratch/hbo_predictions.csv", index=False)
print("\nPredictions saved to scratch/hbo_predictions.csv")
