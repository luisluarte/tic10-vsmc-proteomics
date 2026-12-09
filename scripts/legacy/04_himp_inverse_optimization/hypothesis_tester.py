import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
from scipy.optimize import minimize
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

print("Loading base data...")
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
W_dir_base = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir_base, 0)
W_dir_base[W_dir_base < 0] = 0

hypotheses = {
    'Baseline (No Injection)': [],
    'CLPP -> SDHA': [('CLPP', 'SDHA')],
    'CLPP -> NDUFS1': [('CLPP', 'NDUFS1')],
    'CLPP -> MDH2': [('CLPP', 'MDH2')],
    'ALL THREE': [('CLPP', 'SDHA'), ('CLPP', 'NDUFS1'), ('CLPP', 'MDH2')]
}

probabilities = [0.1, 0.5, 0.9, 0.99]
results = []

print("Running Hypothesis Injections...")
for h_name, edges in hypotheses.items():
    if not edges:
        probs = [0.0]
    else:
        probs = probabilities
        
    for p in probs:
        W_mod = W_dir_base.copy()
        for u, v in edges:
            if u in node_idx and v in node_idx:
                W_mod[node_idx[u], node_idx[v]] = p
                
        valid_edges = W_mod > 0
        costs_mod = np.zeros_like(W_mod)
        costs_mod[valid_edges] = -np.log(W_mod[valid_edges])
        
        edge_temp = np.zeros_like(W_mod)
        for t_idx in top_20_global_idx:
            D, pred = shortest_path(sp.csr_matrix(costs_mod), method='auto', directed=True, indices=t_idx, return_predecessors=True)
            for i in range(N):
                curr = i
                while curr != t_idx and curr >= 0:
                    pr = pred[curr]
                    if pr < 0: break
                    edge_temp[pr, curr] += 1
                    edge_temp[curr, pr] += 1
                    curr = pr
                    
        active_temps = edge_temp[valid_edges]
        if len(active_temps) <= 150:
            threshold = 0
        else:
            threshold = np.partition(active_temps, -150)[-150]
            
        keep_sub = (edge_temp >= threshold) & valid_edges
        costs_sub = np.zeros_like(costs_mod)
        costs_sub[keep_sub] = costs_mod[keep_sub]
        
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
        
        # Check if the injected edges actually made it into the top 150 subgraph!
        edges_included = []
        for u, v in edges:
            if u in node_idx and v in node_idx:
                if keep_sub[node_idx[u], node_idx[v]] or keep_sub[node_idx[v], node_idx[u]]:
                    edges_included.append(f"{u}->{v}")
                    
        included_str = ", ".join(edges_included) if edges_included else "None"
        
        results.append({
            'Hypothesis': h_name, 
            'Edge_Probability': p, 
            'Explained_Variance': exp_var,
            'Edges_In_Subgraph': included_str
        })
        print(f"{h_name:<25} | P={p:<4} | VarExpl: {exp_var*100:5.2f}% | In Subgraph: {included_str}")

df = pd.DataFrame(results)
df.to_csv("data/scratch/hypothesis_results.csv", index=False)
print("Done! Saved to scratch/hypothesis_results.csv")