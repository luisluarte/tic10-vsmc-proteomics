import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings("ignore")

def loss_and_grad(x, T_sub, y_true):
    diff = T_sub.dot(x) - y_true
    loss_data = np.sum(np.log(np.cosh(diff)))
    grad_data = T_sub.T.dot(np.tanh(diff))
    
    alpha = 0.1; l1_ratio = 0.95
    l1_smooth = np.sum(np.sqrt(x**2 + 1e-8) - 1e-4)
    grad_l1 = x / np.sqrt(x**2 + 1e-8)
    l2_loss = 0.5 * np.sum(x**2)
    grad_l2 = x
    return loss_data + alpha * (l1_ratio * l1_smooth + (1 - l1_ratio) * l2_loss), grad_data + alpha * (l1_ratio * grad_l1 + (1 - l1_ratio) * grad_l2)

def run_dropout_iteration(seed):
    np.random.seed(seed)
    
    drop_mask = np.random.rand(num_valid) < 0.10
    costs_drop = np.zeros_like(costs_base)
    keep_rows = active_rows[~drop_mask]
    keep_cols = active_cols[~drop_mask]
    costs_drop[keep_rows, keep_cols] = costs_base[keep_rows, keep_cols]
    
    dropped_orig = []
    for u, v in orig_edges_idx:
        # 0 means dropped because we use np.zeros_like
        if costs_drop[u, v] == 0 and costs_drop[v, u] == 0:
            dropped_orig.append((u, v))
            
    edge_temp = np.zeros_like(W_dense)
    for t_idx in top_20_global_idx:
        D, pred = shortest_path(sp.csr_matrix(costs_drop), method='auto', directed=True, indices=t_idx, return_predecessors=True)
        for i in range(N):
            curr = i
            while curr != t_idx and curr >= 0:
                p = pred[curr]
                if p < 0: break
                edge_temp[p, curr] += 1
                edge_temp[curr, p] += 1
                curr = p
                
    keep_mask_full = np.zeros_like(W_dense, dtype=bool)
    keep_mask_full[keep_rows, keep_cols] = True
    active_temps = edge_temp[keep_mask_full]
    
    if len(active_temps) <= 150:
        threshold = 0
    else:
        threshold = np.partition(active_temps, -150)[-150]
        
    keep_sub = (edge_temp >= threshold) & keep_mask_full
    costs_sub = np.zeros_like(costs_base)
    costs_sub[keep_sub] = costs_drop[keep_sub]
    
    D_sub = shortest_path(sp.csr_matrix(costs_sub), method='auto', directed=True)
    D_sub[np.isinf(D_sub)] = 99999.0
    W_decay = np.exp(-0.60 * D_sub)
    np.fill_diagonal(W_decay, 0)
    rs = W_decay.sum(axis=1)
    rs[rs == 0] = 1
    T_full = W_decay / rs[:, None]
    
    T_sub = T_full[top_20_global_idx, :]
    
    res = minimize(loss_and_grad, x0=np.zeros(N), args=(T_sub, y_true), method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': 300, 'ftol': 1e-5})
    exp_var = max(0, 1.0 - (res.fun / base_loss))
    
    return exp_var, dropped_orig

def main():
    global num_valid, active_rows, active_cols, costs_base, W_dense, N, top_20_global_idx, y_true, bounds, base_loss, orig_edges_idx
    
    print("Loading data for Monte Carlo Edge Dropout...")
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
    sorted_active_idx = active_idx[np.argsort(pi_target)[::-1]]
    top_20_global_idx = sorted_active_idx[:20]
    y_true = Y_obs[top_20_global_idx]
    
    base_loss = np.sum(np.log(np.cosh(y_true)))

    bounds = [(-5.0, 5.0)] * N
    for idx in top_20_global_idx:
        bounds[idx] = (0.0, 0.0)

    W_dense = sp.coo_matrix((himp_net["theta"], ([node_idx[u] for u in himp_net["ProtA"]], [node_idx[v] for v in himp_net["ProtB"]])), shape=(N, N)).toarray()
    W_dense = (W_dense + W_dense.T) / 2.0

    evals, evecs = eigh(W_dense)
    evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
    W_dir = evecs @ np.diag(evals_dir) @ evecs.T
    np.fill_diagonal(W_dir, 0)
    W_dir[W_dir < 0] = 0

    valid_edges = W_dir > 0
    active_rows, active_cols = np.where(valid_edges)
    num_valid = len(active_rows)
    
    costs_base = np.zeros_like(W_dir)
    costs_base[valid_edges] = -np.log(W_dir[valid_edges])

    orig_df = pd.read_csv("data/scratch/tic10_t20_edges.csv")
    orig_edges_idx = [(node_idx[r["source"]], node_idx[r["target"]]) for _, r in orig_df.iterrows()]
    
    edge_stats = {e: {'kept_var': [], 'dropped_var': []} for e in orig_edges_idx}
    
    print("Running 500 Monte Carlo Iterations (10% Edge Dropout)...")
    with ProcessPoolExecutor(max_workers=30) as executor:
        for i, (exp_var, dropped_orig) in enumerate(executor.map(run_dropout_iteration, range(500))):
            if i % 50 == 0:
                print(f"Completed {i}/500 iterations. Last Explained Variance: {exp_var:.4f}")
            for e in orig_edges_idx:
                if e in dropped_orig or (e[1], e[0]) in dropped_orig:
                    edge_stats[e]['dropped_var'].append(exp_var)
                else:
                    edge_stats[e]['kept_var'].append(exp_var)

    results = []
    for e, stats in edge_stats.items():
        v_kept = np.mean(stats['kept_var']) if stats['kept_var'] else 0.6558
        v_dropped = np.mean(stats['dropped_var']) if stats['dropped_var'] else v_kept
        importance = max(0, v_kept - v_dropped)
        results.append({
            'source': nodes[e[0]],
            'target': nodes[e[1]],
            'importance_score': importance,
            'drop_count': len(stats['dropped_var']),
            'v_kept': v_kept,
            'v_dropped': v_dropped
        })
        
    df_res = pd.DataFrame(results)
    max_imp = df_res['importance_score'].max()
    df_res['certainty_weight'] = df_res['importance_score'] / (max_imp + 1e-8)
    
    # Save the original edges but with certainty weights appended!
    orig_df['certainty_weight'] = df_res['certainty_weight']
    orig_df['importance_score'] = df_res['importance_score']
    orig_df.to_csv("data/scratch/tic10_t20_edges_uncertainty.csv", index=False)
    print("Done! Saved uncertainty scores to scratch/tic10_t20_edges_uncertainty.csv")

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.set_start_method('fork')
    main()
