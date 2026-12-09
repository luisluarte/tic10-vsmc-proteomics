import pandas as pd
import networkx as nx

edges = pd.read_csv("data/scratch/tic10_t20_edges_uncertainty.csv")
de = pd.read_csv("data/DE_analysis.csv")
de_map = dict(zip(de['ID'], de['logFC']))

G = nx.Graph()
for _, r in edges.iterrows():
    G.add_edge(r['source'], r['target'], weight=r['certainty_weight'])

targets = ['NDUFS1', 'SDHA']
source = 'CLPP'

for t in targets:
    path = nx.shortest_path(G, source, t, weight=None)
    print(f"\nPath: {source} -> {t}")
    for i in range(len(path)-1):
        w = G[path[i]][path[i+1]]['weight']
        print(f"  {path[i]} -- {path[i+1]} : Certainty {w:.4f}")