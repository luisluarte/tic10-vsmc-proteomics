import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
from scipy.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

print("Extracting T=20 optimal subnetwork data...")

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
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])
sorted_active_idx = active_idx[np.argsort(pi_target)[::-1]]

# 2. Deconvolution
i_idx = [node_idx[u] for u in himp_net["ProtA"]]
j_idx = [node_idx[v] for v in himp_net["ProtB"]]
W_dense = sp.coo_matrix((himp_net["theta"], (i_idx, j_idx)), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

evals, evecs = eigh(W_dense)
evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
W_dir = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir, 0)
W_dir[W_dir < 0] = 0

valid_edges = W_dir > 0
costs_base = np.zeros_like(W_dir)
costs_base[valid_edges] = -np.log(W_dir[valid_edges])

# 3. Target Definition
top_20_global_idx = sorted_active_idx[:20]
top_20_names = [nodes[idx] for idx in top_20_global_idx]

# 4. Pathway Tracing
edge_temp = np.zeros_like(W_dense)
for global_t_idx in top_20_global_idx:
    D_base, pred = shortest_path(sp.csr_matrix(costs_base), method='auto', directed=True, indices=global_t_idx, return_predecessors=True)
    for i in range(N):
        curr = i
        while curr != global_t_idx and curr >= 0:
            p = pred[curr]
            if p < 0: break
            edge_temp[p, curr] += 1
            edge_temp[curr, p] += 1
            curr = p

# 5. Extract Edges (Top 150)
active_temps = edge_temp[valid_edges]
threshold = np.partition(active_temps, -150)[-150]
keep_mask = (edge_temp >= threshold) & valid_edges

# 6. Run Inverse Optimizer to find sources
costs_sub = np.zeros_like(costs_base)
costs_sub[keep_mask] = costs_base[keep_mask]

D_sub = shortest_path(sp.csr_matrix(costs_sub), method='auto', directed=True)
D_sub[np.isinf(D_sub)] = 99999.0
W_decay = np.exp(-0.60 * D_sub)
np.fill_diagonal(W_decay, 0)
rs = W_decay.sum(axis=1)
rs[rs == 0] = 1
T_full = W_decay / rs[:, None]

T_sub = T_full[top_20_global_idx, :]
y_true = Y_obs[top_20_global_idx]

bounds = [(-5.0, 5.0)] * N
for idx in top_20_global_idx:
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
x_opt = res.x

rows, cols = np.where(keep_mask)
edge_data = []
seen_edges = set()
for r, c in zip(rows, cols):
    u, v = min(r, c), max(r, c)
    if (u, v) not in seen_edges:
        seen_edges.add((u, v))
        edge_data.append({"source": nodes[u], "target": nodes[v], "weight": edge_temp[r, c]})
        
edges_df = pd.DataFrame(edge_data)
edges_df.to_csv("data/scratch/tic10_t20_edges.csv", index=False)

unique_nodes = list(set(edges_df["source"]).union(set(edges_df["target"])))
node_data = []
for n in unique_nodes:
    idx = node_idx[n]
    if n in top_20_names:
        ntype = "Target"
    elif x_opt[idx] < -0.1:
        ntype = "Source (Negative)"
    elif x_opt[idx] > 0.1:
        ntype = "Source (Positive)"
    else:
        ntype = "Mediator"
    
    node_data.append({
        "node": n, 
        "type": ntype,
        "x_score": x_opt[idx]
    })
    
nodes_df = pd.DataFrame(node_data)
nodes_df.to_csv("data/scratch/tic10_t20_nodes.csv", index=False)

print("Exported subnetwork data to CSV.")
