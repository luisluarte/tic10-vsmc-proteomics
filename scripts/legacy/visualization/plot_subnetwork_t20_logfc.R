suppressMessages(library(igraph))
suppressMessages(library(ggraph))
suppressMessages(library(ggplot2))

print("Loading data...")
edges <- read.csv("data/scratch/tic10_t20_edges.csv")
nodes <- read.csv("data/scratch/tic10_t20_nodes.csv")
de_data <- read.csv("data/DE_analysis.csv")

de_data <- de_data[!duplicated(de_data$ID), ]
nodes <- merge(nodes, de_data[, c("ID", "logFC")], by.x="node", by.y="ID", all.x=TRUE)
nodes$logFC[is.na(nodes$logFC)] <- 0

g <- graph_from_data_frame(d = edges, vertices = nodes, directed = FALSE)
set.seed(42)

print("Plotting with ggraph...")
p <- ggraph(g, layout = "fr") + 
  geom_edge_link(aes(edge_alpha = weight, edge_width = weight), color="gray70", show.legend = FALSE) +
  geom_node_point(aes(color = logFC), size = 8) +
  geom_node_text(aes(label = name), repel = TRUE, size = 3.5, color="black", fontface="bold") +
  scale_color_gradient2(low = "#0055ff", mid = "gray90", high = "#ff3333", midpoint = 0, 
                        name="Log2 Fold Change", limits=c(-3.5, 3.5), oob=scales::squish) +
  scale_edge_width(range = c(0.5, 3)) +
  scale_edge_alpha(range = c(0.3, 0.9)) +
  theme_graph(background = "white", base_family = "sans") +
  theme(
    legend.position = "bottom", 
    legend.text = element_text(color="black", size=10),
    legend.title = element_text(color="black", size=12, face="bold"),
    legend.key.width = unit(2, "cm"),
    plot.title = element_text(color="black", size=20, face="bold", hjust=0.5),
    plot.subtitle = element_text(color="gray30", size=14, hjust=0.5)
  ) +
  ggtitle("TIC10 Global Optimal Subnetwork (T=20)", 
          subtitle = "Nodes colored by Empirical Log2 Fold Change")

ggsave("figures/scratch/tic10_t20_ggraph_logfc.pdf", plot=p, width=14, height=12, bg="white")
print("Saved to scratch/tic10_t20_ggraph_logfc.pdf")