suppressMessages(library(igraph))
suppressMessages(library(ggraph))
suppressMessages(library(ggplot2))

print("Loading data...")
edges <- read.csv("data/scratch/tic10_t20_edges.csv")
nodes <- read.csv("data/scratch/tic10_t20_nodes.csv")

nodes$type <- factor(nodes$type, levels = c("Target", "Source (Negative)", "Source (Positive)", "Mediator"))
g <- graph_from_data_frame(d = edges, vertices = nodes, directed = FALSE)
set.seed(42)

print("Plotting with ggraph...")
p <- ggraph(g, layout = "fr") + 
  geom_edge_link(aes(edge_alpha = weight, edge_width = weight), color="gray70", show.legend = FALSE) +
  geom_node_point(aes(color = type), size = 7) +
  geom_node_text(aes(label = name), repel = TRUE, size = 3.5, color="white", fontface="bold") +
  scale_color_manual(values = c(
      "Target" = "#ff3333", 
      "Source (Negative)" = "#00ccff",
      "Source (Positive)" = "#ffcc00",
      "Mediator" = "#888888"
  )) +
  scale_edge_width(range = c(0.5, 3)) +
  scale_edge_alpha(range = c(0.3, 0.9)) +
  theme_graph(background = "#111111") +
  theme(
    legend.position = "bottom", 
    legend.text = element_text(color="white", size=12), 
    legend.title = element_blank(),
    plot.title = element_text(color="white", size=20, face="bold", hjust=0.5),
    plot.subtitle = element_text(color="gray70", size=14, hjust=0.5)
  ) +
  ggtitle("TIC10 Global Optimal Subnetwork (T=20)", 
          subtitle = "Red = Top 20 Targets | Blue = Inverse Optimizer Activated Sources")

ggsave("figures/scratch/tic10_t20_ggraph.png", plot=p, width=14, height=12, dpi=300, bg="#111111")
print("Saved to scratch/tic10_t20_ggraph.png")
