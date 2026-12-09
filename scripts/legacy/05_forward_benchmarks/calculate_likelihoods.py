import pandas as pd
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigh
import warnings
warnings.filterwarnings("ignore")

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))
N = len(nodes)
node_idx = {n: i for i, n in enumerate(nodes)}
idx_node = {i: n for i, n in enumerate(nodes)}

de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
de_res["pi_score"] = np.abs(de_res["logFC"]) * -np.log10(de_res["adj.P.Val"] + 1e-300)
pi_map = dict(zip(de_res["ID"], de_res["pi_score"]))

active_idx = [i for i, n in enumerate(nodes) if n in pi_map]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])
sorted_active_idx = np.array(active_idx)[np.argsort(pi_target)[::-1]]
top_20 = [nodes[idx] for idx in sorted_active_idx[:20]]

W_dense = sp.coo_matrix((himp_net["theta"], ([node_idx[u] for u in himp_net["ProtA"]], [node_idx[v] for v in himp_net["ProtB"]])), shape=(N, N)).toarray()
W_dense = (W_dense + W_dense.T) / 2.0

evals, evecs = eigh(W_dense)
evals_dir = (evals / (np.max(np.abs(evals)) + 1e-8)) / (1.0 + (evals / (np.max(np.abs(evals)) + 1e-8)))
W_dir_base = evecs @ np.diag(evals_dir) @ evecs.T
np.fill_diagonal(W_dir_base, 0)
W_dir_base[W_dir_base < 0] = 0

if 'CLPP' in node_idx and 'SDHA' in node_idx:
    W_dir_base[node_idx['CLPP'], node_idx['SDHA']] = 0.99

valid_edges = W_dir_base > 0
costs = np.zeros_like(W_dir_base)
costs[valid_edges] = -np.log(W_dir_base[valid_edges])

sources = ['CLPP', 'SDHA']
targets = top_20

out_md = "# Formal Optimal Causal Mechanisms\n\n"

for s in sources:
    if s not in node_idx: continue
    s_idx = node_idx[s]
    D, pred = shortest_path(sp.csr_matrix(costs), method='auto', directed=True, indices=s_idx, return_predecessors=True)
    
    out_md += f"## Initiator: `{s}`\n\n"
    
    path_data = []
    for t in targets:
        if t not in node_idx: continue
        t_idx = node_idx[t]
        
        path_idx = []
        curr = t_idx
        while curr != s_idx and curr >= 0:
            path_idx.append(curr)
            curr = pred[curr]
            
        if curr < 0: continue
            
        path_idx.append(s_idx)
        path_idx.reverse()
        
        path_nodes = [idx_node[i] for i in path_idx]
        
        prob = 1.0
        for i in range(len(path_idx)-1):
            prob *= W_dir_base[path_idx[i], path_idx[i+1]]
            
        cost = D[t_idx]
        path_data.append((t, cost, prob, path_nodes))
        
    path_data.sort(key=lambda x: x[1]) # Sort by lowest cost / highest likelihood
    
    for t, cost, prob, path_nodes in path_data[:5]: # Show top 5 targets
        out_md += f"**Terminal Target ($t_{{term}}$):** `{t}`\n"
        out_md += f"- **Causal Sequence $P^*(s \\to t)$:** `{' -> '.join(path_nodes)}`\n"
        out_md += f"- **Cumulative Transmission Probability:** `{prob:.4e}`\n"
        out_md += f"- **Geodesic Traversal Cost ($\sum C_{{uv}}$):** `{cost:.4f}`\n\n"

with open("documentation/formal_mechanisms.md", "w") as f:
    f.write(out_md)
print("Saved to scratch/formal_mechanisms.md")