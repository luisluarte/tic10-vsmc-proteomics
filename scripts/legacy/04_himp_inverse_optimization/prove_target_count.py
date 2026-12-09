import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings("ignore")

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

W_dense = sp.coo_matrix((himp_net["theta"], ([node_idx[u] for u in himp_net["ProtA"]], [node_idx[v] for v in himp_net["ProtB"]])), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0
evals, evecs = eigh(W_dense)
evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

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
    
    bounds = [(-5.0, 5.0)] * N
    for idx in eval_indices:
        bounds[idx] = (0.0, 0.0)
        
    def loss_and_grad(x):
        diff = T_sub.dot(x) - y_true
        loss_data = np.sum(np.log(np.cosh(diff)))
        grad_data = T_sub.T.dot(np.tanh(diff))
        
        alpha = 0.1; l1_ratio = 0.95
        l1_smooth = np.sum(np.sqrt(x**2 + 1e-8) - 1e-4)
        grad_l1 = x / np.sqrt(x**2 + 1e-8)
        l2_loss = 0.5 * np.sum(x**2)
        grad_l2 = x
        return loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss), grad_data + alpha * (l1_ratio * grad_l1 + (1 - l1_ratio) * grad_l2)
        
    res = minimize(loss_and_grad, x0=np.zeros(N), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 300, 'ftol': 1e-5})
    active_sources = np.sum(np.abs(res.x) > 0.01)
    return res.fun, active_sources

def run_null(args):
    trace_indices, eval_indices = args
    loss, _ = compute_subgraph(trace_indices, eval_indices)
    return loss

def main():
    print("================================================================================")
    print("ULTIMATE PROOF: SWEEPING NUMBER OF TARGET NODES (T = 1 TO 100)")
    print("================================================================================")
    
    T_list = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 75, 100]
    N_NULL = 50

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
        with ProcessPoolExecutor(max_workers=30) as executor:
            for l in executor.map(run_null, null_target_sets):
                null_losses.append(l)
                
        p_val = np.sum(np.array(null_losses) <= t_loss) / N_NULL
        p_val = max(p_val, 1.0/N_NULL)
        print(f"Null Loss Range: [{min(null_losses):.2f} - {max(null_losses):.2f}] | P-Value: <= {p_val:.4f}")
        
        results_loss.append(t_loss)
        results_comp.append(t_comp)
        results_pval.append(p_val)

    df = pd.DataFrame({
        "T": T_list,
        "Loss": results_loss,
        "Complexity": results_comp,
        "P_Value": results_pval
    })
    df.to_csv("data/scratch/target_sweep_results.csv", index=False)

    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    ax1.plot(T_list, results_loss, marker='o', color='#00ffcc', linewidth=3)
    ax1.set_ylabel("Inverse Optimizer Loss", fontsize=12, fontweight='bold', color='#00ffcc')
    ax1.grid(True, alpha=0.2)
    ax1.set_title("Robustness Sweep: Performance vs Number of Included DE Targets", fontsize=16, fontweight='bold')

    ax2.plot(T_list, results_comp, marker='s', color='#ff3333', linewidth=3, linestyle='--')
    ax2.set_ylabel("Complexity (Upstream Targets)", fontsize=12, fontweight='bold', color='#ff3333')
    ax2.grid(True, alpha=0.2)

    ax3.plot(T_list, results_pval, marker='^', color='white', linewidth=3)
    ax3.axhline(0.05, color='yellow', linestyle=':', label='p=0.05 threshold')
    ax3.set_yscale('log')
    ax3.set_ylabel("Permutation P-Value", fontsize=12, fontweight='bold', color='white')
    ax3.set_xlabel("Number of Included DE Targets (T)", fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)

    sweet_spot = T_list[np.argmin(results_loss)]
    for ax in [ax1, ax2, ax3]:
        ax.axvline(10, color='gray', linestyle='--', alpha=0.5, label='Original Selection (T=10)')

    fig.tight_layout()
    fig.savefig("figures/scratch/target_sweep_optimality.png", dpi=300, bbox_inches="tight")
    print("Plot saved to scratch/target_sweep_optimality.png")

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.set_start_method('fork')
    main()
