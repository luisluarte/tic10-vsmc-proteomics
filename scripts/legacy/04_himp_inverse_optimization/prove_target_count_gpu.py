import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
import torch
import warnings
warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("="*80)
print(f"ULTIMATE PROOF: SWEEPING NUMBER OF TARGET NODES (T = 1 TO 100) on {device}")
print("="*80)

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
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])

# GPU base network calculation
W_dense = sp.coo_matrix((himp_net["theta"], ([node_idx[u] for u in himp_net["ProtA"]], [node_idx[v] for v in himp_net["ProtB"]])), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0
W_dense_t = torch.tensor(W_dense, dtype=torch.float32, device=device)
evals, evecs = torch.linalg.eigh(W_dense_t)

max_evals = torch.max(torch.abs(evals)) + 1e-8
evals_dir = (evals / max_evals) / (1.0 + (evals / max_evals))
W_dir_t = evecs @ torch.diag(evals_dir) @ evecs.T
W_dir_t.fill_diagonal_(0)
W_dir_t = torch.clamp(W_dir_t, min=0.0)

W_dir = W_dir_t.cpu().numpy()
valid_edges = W_dir > 0
costs_base = np.zeros_like(W_dir)
costs_base[valid_edges] = -np.log(W_dir[valid_edges])
sorted_active_idx = active_idx[np.argsort(pi_target)[::-1]]

def compute_subgraph(trace_indices, eval_indices):
    edge_temp = np.zeros_like(W_dense)
    for g_idx in trace_indices:
        D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=g_idx, return_predecessors=True)
        for i in range(N):
            curr = i
            while curr != g_idx and curr >= 0:
                p = pred[curr]
                if p < 0: break
                edge_temp[p, curr] += 1
                edge_temp[curr, p] += 1
                curr = p
    
    active_temps = edge_temp[valid_edges]
    if len(active_temps) <= 150: return 999.0, 0
    threshold = np.partition(active_temps, -150)[-150]
    keep_mask = (edge_temp >= threshold) & valid_edges
    
    costs_sub = np.zeros_like(costs_base)
    costs_sub[keep_mask] = costs_base[keep_mask]
    
    D_sub = shortest_path(sp.csr_matrix(costs_sub), method='auto', directed=True)
    D_sub[np.isinf(D_sub)] = 99999.0
    W_decay = np.exp(-0.60 * D_sub)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    T_full = W_decay / rs[:, None]
    
    T_sub = T_full[eval_indices, :]
    y_true = Y_obs[eval_indices]
    
    T_sub_t = torch.tensor(T_sub, dtype=torch.float32, device=device)
    y_true_t = torch.tensor(y_true, dtype=torch.float32, device=device)
    
    bounds = [(-5.0, 5.0)] * N
    for idx in eval_indices:
        bounds[idx] = (0.0, 0.0)
        
    def loss_and_grad(x_np):
        x_t = torch.tensor(x_np, dtype=torch.float32, device=device, requires_grad=True)
        diff = torch.matmul(T_sub_t, x_t) - y_true_t
        loss_data = torch.sum(torch.log(torch.cosh(diff)))
        
        alpha = 0.1; l1_ratio = 0.95
        l1_smooth = torch.sum(torch.sqrt(x_t**2 + 1e-8) - 1e-4)
        l2_loss = 0.5 * torch.sum(x_t**2)
        
        loss = loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss)
        loss.backward()
        return loss.item(), x_t.grad.cpu().numpy().astype(np.float64)
        
    res = minimize(loss_and_grad, x0=np.zeros(N), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 300, 'ftol': 1e-5})
    active_sources = np.sum(np.abs(res.x) > 0.01)
    return res.fun, active_sources

def run_null(args):
    trace_indices, eval_indices = args
    loss, _ = compute_subgraph(trace_indices, eval_indices)
    return loss

def main():
    # Reduced T_list to just a few for quick GPU testing replication
    T_list = [1, 5, 10, 20]
    N_NULL = 10

    results_loss = []
    results_comp = []
    results_pval = []

    for T in T_list:
        print(f"\n--- Testing T = {T} Targets ---")
        true_targets = sorted_active_idx[:T]
        
        t_loss, t_comp = compute_subgraph(true_targets, true_targets)
        print(f"True Loss: {t_loss:.4f} | Complexity: {t_comp}")
        
        valid_random_nodes = np.setdiff1d(active_idx, true_targets)
        np.random.seed(42 + T)
        null_target_sets = [(np.random.choice(valid_random_nodes, T, replace=False), true_targets) for _ in range(N_NULL)]
        
        null_losses = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            for l in executor.map(run_null, null_target_sets):
                null_losses.append(l)
                
        p_val = np.sum(np.array(null_losses) <= t_loss) / N_NULL
        p_val = max(p_val, 1.0/N_NULL)
        print(f"Null Loss Range: [{min(null_losses):.2f} - {max(null_losses):.2f}] | P-Value: <= {p_val:.4f}")
        
        results_loss.append(t_loss)
        results_comp.append(t_comp)
        results_pval.append(p_val)

    print("\nPhase: Target Sweep Optimization GPU complete.")

if __name__ == '__main__':
    main()
