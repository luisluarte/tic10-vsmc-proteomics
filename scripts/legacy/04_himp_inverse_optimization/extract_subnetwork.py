import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
import warnings
warnings.filterwarnings("ignore")

print("Extracting 150-edge subnetwork data...")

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

# 3. Identify Top 10 Targets
top_10_indices = np.argsort(pi_target)[-10:][::-1]
top_10_global_idx = active_idx[top_10_indices]
top_10_names = [nodes[idx] for idx in top_10_global_idx]

# 4. Pathway Tracing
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

# 5. Extract Edges
active_temps = edge_temp[valid_edges]
threshold = np.partition(active_temps, -150)[-150]
keep_mask = (edge_temp >= threshold) & valid_edges

rows, cols = np.where(keep_mask)
edge_data = []
seen_edges = set()
for r, c in zip(rows, cols):
    u, v = min(r, c), max(r, c)
    if (u, v) not in seen_edges:
        seen_edges.add((u, v))
        edge_data.append({"source": nodes[u], "target": nodes[v], "weight": edge_temp[r, c]})
        
edges_df = pd.DataFrame(edge_data)
edges_df.to_csv("data/scratch/tic10_subnetwork_edges.csv", index=False)

# 6. Extract Nodes
unique_nodes = list(set(edges_df["source"]).union(set(edges_df["target"])))
node_data = []
for n in unique_nodes:
    node_type = "Target (High DE)" if n in top_10_names else "Mediator / Source"
    node_data.append({"node": n, "type": node_type})
    
nodes_df = pd.DataFrame(node_data)
nodes_df.to_csv("data/scratch/tic10_subnetwork_nodes.csv", index=False)

print("Exported subnetwork data to CSV.")
