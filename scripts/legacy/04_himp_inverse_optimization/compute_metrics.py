import pandas as pd
import networkx as nx
import numpy as np

edges = pd.read_csv("data/scratch/tic10_t20_edges.csv")
nodes = pd.read_csv("data/scratch/tic10_t20_nodes.csv")
de_data = pd.read_csv("data/DE_analysis.csv").drop_duplicates(subset=["ID"])

G = nx.from_pandas_edgelist(edges, 'source', 'target', ['weight'])

degree = dict(G.degree())
distance_dict = {(u, v): 1.0 / (d['weight'] + 1e-8) for u, v, d in G.edges(data=True)}
nx.set_edge_attributes(G, distance_dict, 'distance')

betweenness = nx.betweenness_centrality(G, weight='distance')
closeness = nx.closeness_centrality(G, distance='distance')
pagerank = nx.pagerank(G, weight='weight')

df = pd.DataFrame({
    'Node': list(G.nodes()),
    'Degree': [degree[n] for n in G.nodes()],
    'Betweenness': [betweenness[n] for n in G.nodes()],
    'Closeness': [closeness[n] for n in G.nodes()],
    'PageRank': [pagerank[n] for n in G.nodes()]
})

df = pd.merge(df, nodes[['node', 'type']], left_on='Node', right_on='node', how='left').drop('node', axis=1)
df = pd.merge(df, de_data[['ID', 'logFC', 'adj.P.Val']], left_on='Node', right_on='ID', how='left').drop('ID', axis=1)

df['logFC'] = df['logFC'].fillna(0)
df['adj.P.Val'] = df['adj.P.Val'].fillna(1.0)
df = df.sort_values('logFC')

df['Betweenness'] = df['Betweenness'].round(4)
df['Closeness'] = df['Closeness'].round(4)
df['PageRank'] = df['PageRank'].round(4)
df['logFC'] = df['logFC'].round(3)
df['adj.P.Val'] = df['adj.P.Val'].apply(lambda x: f"{x:.2e}")

df = df[['Node', 'logFC', 'adj.P.Val', 'type', 'Degree', 'Betweenness', 'Closeness', 'PageRank']]
df.columns = ['Node', 'LogFC', 'Adj. P-Value', 'Role', 'Degree', 'Betweenness', 'Closeness', 'PageRank']

df.to_csv("data/scratch/tic10_t20_metrics.csv", index=False)
print("CSV generated")
