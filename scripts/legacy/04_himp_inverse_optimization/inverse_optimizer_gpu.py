import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import minimize
import torch
import warnings
warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*80)
print(f"EXECUTING INVERSE L-BFGS-B OPTIMIZATION (PyTorch Backend: {device})")
print("="*80)

# 1. Load Data
de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
de_res["pi_score"] = np.abs(de_res["logFC"]) * -np.log10(de_res["adj.P.Val"] + 1e-300)
logfc_map = dict(zip(de_res["ID"], de_res["logFC"]))
pi_map = dict(zip(de_res["ID"], de_res["pi_score"]))

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}

Y_obs = np.zeros(N)
for i, n in enumerate(nodes):
    if n in logfc_map: Y_obs[i] = logfc_map[n]
active_idx = np.where(Y_obs != 0)[0]
y_target = Y_obs[active_idx]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])

# 2. Base Deconvolution (PyTorch eigh)
print("Computing Base Network on GPU...")
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

# Move to PyTorch
W_dense_t = torch.tensor(W_dense, dtype=torch.float32, device=device)
evals, evecs = torch.linalg.eigh(W_dense_t)

max_evals = torch.max(torch.abs(evals)) + 1e-8
evals_dir = (evals / max_evals) / (1.0 + (evals / max_evals))
W_dir_t = evecs @ torch.diag(evals_dir) @ evecs.T
W_dir_t.fill_diagonal_(0)
W_dir_t = torch.clamp(W_dir_t, min=0.0)

W_dir = W_dir_t.cpu().numpy()

costs_base = np.zeros_like(W_dir)
valid_edges = W_dir > 0
costs_base[valid_edges] = -np.log(W_dir[valid_edges])

# 3. Top 10 Targets
top_10_indices = np.argsort(pi_target)[-10:][::-1]
top_10_global_idx = active_idx[top_10_indices]
top_10_names = [nodes[idx] for idx in top_10_global_idx]
print(f"Downstream Signatures: {', '.join(top_10_names)}")

# 4. Extract Pure Subnetwork (~150 edges)
print("Extracting optimal subnetwork (Top 150 edges)...")
edge_temp = np.zeros_like(W_dense)
for global_t_idx in top_10_global_idx:
    D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=global_t_idx, return_predecessors=True)
    for i in range(N):
        curr = i
        while curr != global_t_idx and curr >= 0:
            p = pred[curr]
            if p < 0: break
            edge_temp[p, curr] += 1
            edge_temp[curr, p] += 1
            curr = p

active_temps = edge_temp[valid_edges]
threshold = np.partition(active_temps, -150)[-150]
keep_mask = (edge_temp >= threshold) & valid_edges

costs_sub = np.zeros_like(costs_base)
costs_sub[keep_mask] = costs_base[keep_mask]

# 5. Formulate Transfer Function
D_sub = shortest_path(sp.csr_matrix(costs_sub), method='auto', directed=True)
D_sub[np.isinf(D_sub)] = 99999.0
W_decay = np.exp(-0.60 * D_sub)
np.fill_diagonal(W_decay, 0)
rs = W_decay.sum(axis=1)
rs[rs == 0] = 1
T_full = W_decay / rs[:, None]

T_sub = T_full[top_10_global_idx, :]
y_true = Y_obs[top_10_global_idx]

# 6. Inverse Optimization via L-BFGS-B (PyTorch Autograd)
T_sub_t = torch.tensor(T_sub, dtype=torch.float32, device=device)
y_true_t = torch.tensor(y_true, dtype=torch.float32, device=device)

def loss_and_grad(x_np):
    x_t = torch.tensor(x_np, dtype=torch.float32, device=device, requires_grad=True)
    
    diff = torch.matmul(T_sub_t, x_t) - y_true_t
    loss_data = torch.sum(torch.log(torch.cosh(diff)))
    
    alpha = 0.1
    l1_ratio = 0.95
    
    l1_smooth = torch.sum(torch.sqrt(x_t**2 + 1e-8) - 1e-4)
    l2_loss = 0.5 * torch.sum(x_t**2)
    
    loss = loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss)
    loss.backward()
    
    return loss.item(), x_t.grad.cpu().numpy().astype(np.float64)

bounds = [(-5.0, 5.0)] * N
for idx in top_10_global_idx:
    bounds[idx] = (0.0, 0.0)

print("Running L-BFGS-B Optimizer...")
res = minimize(loss_and_grad, x0=np.zeros(N), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 2000, 'ftol': 1e-9})

print(f"\nOptimization Finished! Success: {res.success}")
print(f"Final Loss: {res.fun:.4f}")

# 7. Extract Predictions
x_opt = res.x
pred_targets = np.abs(x_opt)
top_sources = np.argsort(pred_targets)[-20:][::-1]

print("\n" + "="*80)
print("TOP PREDICTED DRUG TARGETS (ORIGINS OF CASCADE)")
print("="*80)
print(f"{'Protein':<15} | {'Optimized Perturbation':<25} | {'Paths to Downstream'}")
print("-" * 80)

for idx in top_sources:
    if pred_targets[idx] < 0.01: continue
    
    paths_out = 0
    for t_idx in top_10_global_idx:
        if D_sub[idx, t_idx] < 99999.0: paths_out += 1
        
    print(f"{nodes[idx]:<15} | {x_opt[idx]:>25.4f} | {paths_out}/10")
print("="*80)
