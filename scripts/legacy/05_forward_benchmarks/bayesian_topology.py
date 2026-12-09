import pandas as pd
import numpy as np
import scipy.sparse as sp
import optuna

print("="*80)
print("1. LOADING MATRICES & DEFINING MASKS")
print("="*80)

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

i_idx = np.array([node_idx[u] for u in himp_net["ProtA"]])
j_idx = np.array([node_idx[v] for v in himp_net["ProtB"]])
theta_base = himp_net["theta"].values

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map:
        Y_obs[i] = logfc_map[n]

active_idx = np.where(Y_obs != 0)[0]
y_range = np.max(Y_obs) - np.min(Y_obs)

Y_masked = np.zeros((N, len(active_idx)))
for col, target in enumerate(active_idx):
    Y_masked[:, col] = Y_obs
    Y_masked[target, col] = 0.0

# Rebuild Subgraphs from previous calculation to ensure exact match
W_base = sp.coo_matrix((theta_base, (i_idx, j_idx)), shape=(N, N)).tocsr()
cs_base = np.array(W_base.sum(axis=0)).flatten()
cs_base[cs_base == 0] = 1
M_base = W_base.dot(sp.diags(1.0 / cs_base)).tocsr()

Y_prop = sp.eye(N, format="csc")[:, active_idx].toarray()
for _ in range(10): Y_prop = Y_prop + 0.315 * M_base.dot(Y_prop)

propagation_scores = np.zeros(len(active_idx))
weights = np.abs(Y_obs[active_idx])
for col, target_node in enumerate(active_idx):
    arriving_signal = Y_prop[active_idx, col].copy()
    arriving_signal[col] = 0 
    propagation_scores[col] = np.sum(arriving_signal * weights)

top_k_indices = np.argsort(propagation_scores)[::-1][:5]

subgraphs = []
edge_masks = []
for col in top_k_indices:
    signal = Y_prop[:, col]
    threshold = np.percentile(signal[signal > 0], 99) if np.sum(signal > 0) > 0 else 0
    sg_nodes = np.where(signal >= threshold)[0]
    subgraphs.append(sg_nodes)
    
    # Create a fast boolean mask for edges where BOTH source and target are in the subgraph
    sg_set = set(sg_nodes)
    mask = np.array([(u in sg_set and v in sg_set) for u, v in zip(i_idx, j_idx)])
    edge_masks.append(mask)
    print(f"Subgraph (Center: {nodes[active_idx[col]]}) -> Nodes: {len(sg_nodes)}, Internal Edges: {np.sum(mask)}")


print("\n" + "="*80)
print("2. JOINT TOPOLOGICAL & THERMODYNAMIC HBO")
print("="*80)

def objective(trial):
    # Thermodynamic Alphas
    a_g = trial.suggest_float("alpha_global", 0.10, 0.45)
    a_1 = trial.suggest_float("alpha_sg1", 0.10, 0.95)
    a_2 = trial.suggest_float("alpha_sg2", 0.10, 0.95)
    a_3 = trial.suggest_float("alpha_sg3", 0.10, 0.95)
    a_4 = trial.suggest_float("alpha_sg4", 0.10, 0.95)
    a_5 = trial.suggest_float("alpha_sg5", 0.10, 0.95)
    
    # Topological Betas (Log-Uniform to explore 0.1x to 10x multiplier)
    b_1 = trial.suggest_float("beta_sg1", 0.1, 10.0, log=True)
    b_2 = trial.suggest_float("beta_sg2", 0.1, 10.0, log=True)
    b_3 = trial.suggest_float("beta_sg3", 0.1, 10.0, log=True)
    b_4 = trial.suggest_float("beta_sg4", 0.1, 10.0, log=True)
    b_5 = trial.suggest_float("beta_sg5", 0.1, 10.0, log=True)
    
    # 1. Modify Topology
    theta_mod = theta_base.copy()
    theta_mod[edge_masks[0]] *= b_1
    theta_mod[edge_masks[1]] *= b_2
    theta_mod[edge_masks[2]] *= b_3
    theta_mod[edge_masks[3]] *= b_4
    theta_mod[edge_masks[4]] *= b_5
    
    W_mod = sp.coo_matrix((theta_mod, (i_idx, j_idx)), shape=(N, N)).tocsr()
    cs = np.array(W_mod.sum(axis=0)).flatten()
    cs[cs == 0] = 1
    M_mod = W_mod.dot(sp.diags(1.0 / cs)).tocsr()
    
    # 2. Modify Thermodynamics
    A_diag = np.full(N, a_g)
    A_diag[subgraphs[0]] = a_1
    A_diag[subgraphs[1]] = a_2
    A_diag[subgraphs[2]] = a_3
    A_diag[subgraphs[3]] = a_4
    A_diag[subgraphs[4]] = a_5
    
    AM = sp.diags(A_diag).dot(M_mod)
    
    # 3. Simulate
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

print("Executing Joint Bayesian Search Space (50 Trials)...")
study.optimize(objective, n_trials=50, show_progress_bar=False)

print("\n" + "="*80)
print("HBO COMPLETE: OPTIMAL CONFIGURATION")
print("="*80)
best = study.best_params
print("Global Alpha : {:.4f}".format(best["alpha_global"]))
for i in range(1, 6):
    print("Subgraph {}   : Alpha = {:.4f} | Beta (Topology) = {:.2f}x".format(i, best[f"alpha_sg{i}"], best[f"beta_sg{i}"]))
print("Peak NRMSE   : {:.2f}%".format(study.best_value * 100))

# Save
theta_mod = theta_base.copy()
for i in range(5): theta_mod[edge_masks[i]] *= best[f"beta_sg{i+1}"]
W_mod = sp.coo_matrix((theta_mod, (i_idx, j_idx)), shape=(N, N)).tocsr()
cs = np.array(W_mod.sum(axis=0)).flatten()
cs[cs == 0] = 1
M_mod = W_mod.dot(sp.diags(1.0 / cs)).tocsr()

A_diag = np.full(N, best["alpha_global"])
for i in range(5): A_diag[subgraphs[i]] = best[f"alpha_sg{i+1}"]
AM = sp.diags(A_diag).dot(M_mod)

Y_curr = Y_masked.copy()
for _ in range(15): Y_curr = Y_masked + AM.dot(Y_curr)
preds = Y_curr[active_idx, np.arange(len(active_idx))]
obs = Y_obs[active_idx]

df_out = pd.DataFrame({"Gene": [nodes[i] for i in active_idx], "Observed": obs, "Predicted": preds})
df_out.to_csv("data/scratch/joint_hbo_predictions.csv", index=False)
print("\nPredictions saved to scratch/joint_hbo_predictions.csv")
