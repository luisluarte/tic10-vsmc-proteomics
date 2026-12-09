import pandas as pd
import numpy as np
de_res = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])
de_res["pi_score"] = np.abs(de_res["logFC"]) * -np.log10(de_res["adj.P.Val"] + 1e-300)
pi_map = dict(zip(de_res["ID"], de_res["pi_score"]))

himp_net = pd.read_csv("data/scratch/himp_optimized_network.csv")
nodes = list(set(himp_net["ProtA"]).union(set(himp_net["ProtB"])))

active_idx = [i for i, n in enumerate(nodes) if n in pi_map]
pi_target = np.array([pi_map.get(nodes[idx], 0) for idx in active_idx])
sorted_active_idx = np.array(active_idx)[np.argsort(pi_target)[::-1]]
top_20 = [nodes[idx] for idx in sorted_active_idx[:20]]
print("Top 20 Targets:")
print(top_20)