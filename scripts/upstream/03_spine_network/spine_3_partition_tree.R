# ==============================================================================
# S.P.I.N.E. Framework - Phase 3: Binary Partition Tree (Objective Quadrants)
# ==============================================================================
pacman::p_load(
  tidyverse,
  rpart,
  rpart.plot,
  ggplot2
)

setwd(this.path::here())

cat("Loading ablated edges...\n")
edges_df <- read_rds("../../data/SPINE/spine_edges_ablated.rds")

# 1. Train the Binary Partition Tree
cat("Training Binary Partition Tree (rpart)...\n")
# Predict Knockout Impact (Delta_E) using Topological Prob (p_ij) and Robust Coupling (abs_W_AB)
tree_model <- rpart(
  Delta_E ~ p_ij + abs_W_AB, 
  data = filter(edges_df, !is.na(Delta_E)), 
  method = "anova",
  control = rpart.control(cp = 0.005, minsplit = 10) # Pruning controls
)

# Visualize the tree
png("figures/spine_partition_tree.png", width = 800, height = 600)
rpart.plot(tree_model, main = "Objective 2D Quadrant Partitioning (Predicting Knockout Impact)", 
           type = 4, extra = 101, box.palette = "RdYlGn")
dev.off()

# 2. Extract Leaf Nodes (Quadrants)
edges_df$quadrant_mean_E <- predict(tree_model, newdata = edges_df)

# Find the leaf node with the highest average Delta_E
max_E <- max(edges_df$quadrant_mean_E, na.rm = TRUE)

cat("\nObjective Q1 (Upper Right) corresponding to highest systemic breakdown:\n")
cat("- Mean Knockout Impact (Delta E):", max_E, "\n\n")

# Tag edges
edges_df <- edges_df %>%
  mutate(is_Q1_hub = (quadrant_mean_E == max_E))

# 3. Plot the 2D State Space
cat("Generating 2D State Space visualization...\n")
p_space <- ggplot(edges_df, aes(x = abs_W_AB, y = p_ij)) +
  geom_point(aes(color = is_Q1_hub, shape = edge_type), alpha = 0.7, size = 2) +
  scale_color_manual(values = c("FALSE" = "grey60", "TRUE" = "#d73027"), name = "Is Q1 Hub?") +
  theme_minimal(base_size = 14) +
  labs(
    title = "S.P.I.N.E. 2D Interaction Space",
    subtitle = "Red points are objectively mapped Q1 Hubs via Recursive Partitioning",
    x = "Absolute Robust Coupling Score |W_AB|",
    y = "STRING Interaction Probability (p_ij)"
  )

ggsave("figures/spine_2d_quadrants.png", p_space, width = 8, height = 6, dpi = 300)

write_rds(edges_df, "../../data/SPINE/spine_edges_partitioned.rds")
cat("Phase 3 Complete: State space partitioned and plotted.\n")
