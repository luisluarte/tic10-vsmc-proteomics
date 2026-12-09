import pandas as pd
import numpy as np
import torch
import scipy.sparse as sp
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*80)
print(f"Executing Phase 5: TIC10 Target Network Optimization on {device}")
print("="*80)

edges_df = pd.read_csv("data/SPINE/spine_edges_partitioned.csv")
de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])

tic10_targets = ["DRD2", "CLPP", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1"]

target_edges_mask = edges_df['ProtA'].isin(tic10_targets) | edges_df['ProtB'].isin(tic10_targets)
target_edges_idx = np.where(target_edges_mask)[0]
print(f"Identified {len(target_edges_idx)} edges connected directly to TIC10 targets (NO CAP!).")

if len(target_edges_idx) == 0:
    raise ValueError("No TIC10 target edges found.")

nodes = list(set(edges_df["ProtA"]).union(set(edges_df["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

i_idx = [node_idx[u] for u in edges_df["ProtA"]]
j_idx = [node_idx[v] for v in edges_df["ProtB"]]
p_ij = edges_df["p_ij"].values

W_base = sp.coo_matrix((p_ij, (i_idx, j_idx)), shape=(N, N)).toarray()
W_base = W_base + W_base.T
W_base_t = torch.tensor(W_base, dtype=torch.float32, device=device)

y_obs = np.zeros(N)
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
for i, n in enumerate(nodes):
    if n in logfc_map:
        y_obs[i] = logfc_map[n]
y_obs_t = torch.tensor(y_obs, dtype=torch.float32, device=device)

I_t = torch.eye(N, dtype=torch.float32, device=device)
alpha = 0.7

i_idx_target = [i_idx[k] for k in target_edges_idx]
j_idx_target = [j_idx[k] for k in target_edges_idx]
p_start = p_ij[target_edges_idx]

def loss_and_grad(p_optim_np):
    p_optim_t = torch.tensor(p_optim_np, dtype=torch.float32, device=device, requires_grad=True)
    
    W_temp = W_base_t.clone()
    W_temp[i_idx_target, j_idx_target] = p_optim_t
    W_temp[j_idx_target, i_idx_target] = p_optim_t
    
    cs = torch.sum(W_temp, dim=0)
    cs = torch.where(cs == 0, torch.tensor(1.0, device=device), cs)
    
    M_mat = W_temp / cs.unsqueeze(0)
    
    L = I_t - alpha * M_mat
    
    y_pred = torch.linalg.solve(L, y_obs_t.unsqueeze(1)).squeeze()
    
    mse = torch.mean((y_pred - y_obs_t)**2)
    
    mse.backward()
    
    return mse.item(), p_optim_t.grad.cpu().numpy().astype(np.float64)

bounds = [(0.0, 1.0)] * len(p_start)

print(f"Starting optimizer on {len(p_start)} target edges (L-BFGS-B bounded [0,1])...")
res = minimize(loss_and_grad, x0=p_start, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 50})

optimized_p_ij = res.x
delta_p = optimized_p_ij - p_start

results_df = edges_df.iloc[target_edges_idx].copy()
results_df["baseline_p_ij"] = p_start
results_df["optimized_p_ij"] = optimized_p_ij
results_df["delta_p"] = delta_p

def tag_rewiring(dp):
    if dp >= 0.3: return "Induced Interaction"
    if dp <= -0.3: return "Suppressed Interaction"
    return "Stable"

results_df["rewiring_status"] = results_df["delta_p"].apply(tag_rewiring)
results_df = results_df[["ProtA", "ProtB", "baseline_p_ij", "optimized_p_ij", "delta_p", "rewiring_status", "edge_type", "W_AB"]]
results_df = results_df.sort_values(by="delta_p", key=abs, ascending=False)

results_df.to_csv("data/SPINE/tic10_rewiring_results_gpu.csv", index=False)
print("\nPhase 5 Complete!")
print(f"Found {sum(results_df['rewiring_status'] != 'Stable')} significantly rewired interactions.")
