suppressMessages(library(igraph))
suppressMessages(library(ggraph))
suppressMessages(library(ggplot2))
suppressMessages(library(cluster))

print("Loading metrics data...")
metrics <- read.csv("data/scratch/tic10_t20_metrics.csv")
edges <- read.csv("data/scratch/tic10_t20_edges.csv")

feat_cols <- c("LogFC", "Degree", "Betweenness", "Closeness", "PageRank")
X <- metrics[, feat_cols]

# Standardize features
X_scaled <- scale(X)

print("Calculating Silhouette scores for K-Medoids...")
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
metrics$Cluster <- as.factor(pam_final$clustering)

g <- graph_from_data_frame(d = edges, vertices = metrics, directed = FALSE)
set.seed(42)

print("Plotting with ggraph...")
p <- ggraph(g, layout = "fr") + 
  geom_edge_link(aes(edge_alpha = weight, edge_width = weight), color="gray50", show.legend = FALSE) +
  geom_node_point(aes(color = Cluster), size = 8) +
  geom_node_text(aes(label = name), repel = TRUE, size = 3.5, color="white", fontface="bold") +
  scale_color_brewer(palette = "Set1") +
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
  ggtitle(paste("TIC10 T=20 Subnetwork - K-Medoids Clustering (K =", optimal_k, ")"), 
          subtitle = "Clustered by LogFC + Graph Metrics (Degree, Betweenness, Closeness, PageRank)")

ggsave("figures/scratch/tic10_t20_clusters.png", plot=p, width=14, height=12, dpi=300, bg="#111111")
print("Saved to scratch/tic10_t20_clusters.png")