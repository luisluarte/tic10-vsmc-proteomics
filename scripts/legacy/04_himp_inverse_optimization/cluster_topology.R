suppressMessages(library(igraph))
suppressMessages(library(ggraph))
suppressMessages(library(ggplot2))
suppressMessages(library(cluster))

print("Loading data...")
edges <- read.csv("data/scratch/tic10_t20_edges.csv")
nodes <- read.csv("data/scratch/tic10_t20_nodes.csv")

g <- graph_from_data_frame(d = edges, vertices = nodes, directed = FALSE)

# Add inverse weights for distance-based metrics (betweenness, closeness)
E(g)$distance <- 1 / (E(g)$weight + 1e-8)

print("Computing topological metrics...")
nodes$Degree <- degree(g)
nodes$Betweenness <- betweenness(g, weights = E(g)$distance, normalized = TRUE)
nodes$Closeness <- closeness(g, weights = E(g)$distance, normalized = TRUE)
nodes$PageRank <- page_rank(g, weights = E(g)$weight)$vector
nodes$Eigenvector <- eigen_centrality(g, weights = E(g)$weight)$vector
nodes$ClusteringCoeff <- transitivity(g, type="local", isolates="zero")
nodes$Coreness <- coreness(g)
nodes$HubScore <- hub_score(g, weights = E(g)$weight)$vector

feat_cols <- c("Degree", "Betweenness", "Closeness", "PageRank", "Eigenvector", "ClusteringCoeff", "Coreness", "HubScore")
X <- nodes[, feat_cols]

# Replace any NAs with 0 just in case
X[is.na(X)] <- 0

# Standardize
X_scaled <- scale(X)

print("Calculating Silhouette scores for Pure Topology K-Medoids...")
max_k <- 10
sil_scores <- numeric(max_k)
for (k in 2:max_k) {
  pam_res <- pam(X_scaled, k)
  sil_scores[k] <- pam_res$silinfo$avg.width
  print(paste("K =", k, "| Silhouette =", round(sil_scores[k], 4)))
}

optimal_k <- which.max(sil_scores)
print(paste("--> Optimal number of clusters (K) =", optimal_k, "with Silhouette Score =", round(sil_scores[optimal_k], 4)))

pam_final <- pam(X_scaled, optimal_k)
nodes$TopologyCluster <- as.factor(pam_final$clustering)

# Update graph with new attributes
V(g)$TopologyCluster <- nodes$TopologyCluster

set.seed(42)
print("Plotting with ggraph...")
p <- ggraph(g, layout = "fr") + 
  geom_edge_link(aes(edge_alpha = weight, edge_width = weight), color="gray50", show.legend = FALSE) +
  geom_node_point(aes(color = TopologyCluster), size = 8) +
  geom_node_text(aes(label = name), repel = TRUE, size = 3.5, color="white", fontface="bold") +
  scale_color_brewer(palette = "Set2") +
  scale_edge_width(range = c(0.5, 3)) +
  scale_edge_alpha(range = c(0.3, 0.9)) +
  theme_graph(background = "#111111") +
  theme(
    legend.position = "bottom", 
    legend.text = element_text(color="white", size=12),
    legend.title = element_text(color="white", size=14, face="bold"),
    plot.title = element_text(color="white", size=20, face="bold", hjust=0.5),
    plot.subtitle = element_text(color="gray70", size=14, hjust=0.5)
  ) +
  ggtitle(paste("Pure Topology K-Medoids Clustering (K =", optimal_k, ")"), 
          subtitle = "Features: Degree, Betweenness, Closeness, PageRank, Eigenvector, Clustering, Coreness, HubScore")

ggsave("figures/scratch/tic10_t20_topology_clusters.png", plot=p, width=14, height=12, dpi=300, bg="#111111")
write.csv(nodes, "data/scratch/tic10_t20_topology_metrics.csv", row.names=FALSE)
print("Saved to scratch/tic10_t20_topology_clusters.png")