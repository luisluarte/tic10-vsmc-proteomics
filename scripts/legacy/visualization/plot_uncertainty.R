suppressMessages(library(igraph))
suppressMessages(library(ggraph))
suppressMessages(library(ggplot2))
suppressMessages(library(dplyr))
suppressMessages(library(graphlayouts))

nodes <- read.csv("data/scratch/tic10_t20_nodes.csv")
edges <- read.csv("data/scratch/tic10_t20_edges_uncertainty.csv")
de_data <- read.csv("data/DE_analysis.csv")

nodes <- merge(nodes, de_data, by.x="node", by.y="ID", all.x=TRUE)
nodes$logFC[is.na(nodes$logFC)] <- 0
nodes$name <- nodes$node

g <- graph_from_data_frame(d = edges, vertices = nodes, directed = FALSE)

set.seed(42)
p <- ggraph(g, layout = "stress") + 
  geom_edge_link(aes(edge_alpha = certainty_weight, 
                     edge_width = certainty_weight,
                     color = certainty_weight)) +
  geom_node_point(aes(color = logFC), size = 0.1) +
  geom_node_text(aes(label = name), repel = TRUE, max.overlaps=100, size = 3.5, color="white", fontface="bold", bg.color="black", bg.r=0.15) +
  scale_edge_width(range = c(0.1, 2.5), name="Certainty") +
  scale_edge_alpha(range = c(0.2, 1.0), guide="none") +
  scale_edge_color_gradient(low = "#ff4444", high = "#cccccc", name="Certainty") +
  scale_color_gradient2(low = "royalblue", mid = "gray50", high = "firebrick", midpoint = 0, name="Log2FC") +
  theme_graph(background = "#111111") +
  theme(
    legend.position = "right", 
    legend.text = element_text(color="white"),
    legend.title = element_text(color="white", face="bold"),
    plot.title = element_text(color="white", size=22, face="bold", hjust=0.5),
    plot.subtitle = element_text(color="gray70", size=16, hjust=0.5)
  ) +
  ggtitle("TIC10 Optimal Subnetwork (T=20) - Structural Uncertainty", 
          subtitle = "Edge Thickness & Color represent Robustness (10% MC Edge Dropout)")

ggsave("figures/scratch/tic10_t20_uncertainty_plot_v3.png", plot=p, width=16, height=14, dpi=300, bg="#111111")