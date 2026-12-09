library(ggplot2)
library(dplyr)
library(ggrepel)

# Load data
himp <- read.csv("data/scratch/himp_optimized_network.csv")

# Create edge labels for highlighting
himp <- himp %>%
  mutate(
    edge_name = paste(ProtA, ProtB, sep = "-"),
    is_clpp = (ProtA == "CLPP" | ProtB == "CLPP"),
    is_pruned = (p_ij - theta) > 0.4
  )

# Keep only a subset of non-pruned edges to avoid massive overplotting
set.seed(42)
himp_sub <- himp %>%
  filter(!is_clpp & !is_pruned) %>%
  sample_n(min(n(), 5000)) %>%
  bind_rows(himp %>% filter(is_clpp | is_pruned))

# Generate the plot
p <- ggplot(himp_sub, aes(x = p_ij, y = theta)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(aes(color = is_clpp, alpha = is_clpp, size = is_clpp)) +
  scale_color_manual(values = c("FALSE" = "black", "TRUE" = "red")) +
  scale_alpha_manual(values = c("FALSE" = 0.1, "TRUE" = 0.8)) +
  scale_size_manual(values = c("FALSE" = 0.5, "TRUE" = 2)) +
  geom_text_repel(
    data = himp %>% filter(is_clpp & is_pruned) %>% top_n(5, wt = p_ij - theta),
    aes(label = edge_name),
    color = "darkred",
    size = 4,
    box.padding = 0.5,
    max.overlaps = Inf
  ) +
  labs(
    x = bquote("Prior Physical Probability (" ~ p[ij] ~ ")"),
    y = bquote("HIMP Optimized Posterior (" ~ theta[ij] ~ ")"),
    title = "HIMP Dynamic Rewiring: Context-Specific Pruning",
    subtitle = "CLPP interactions are selectively pruned in this context"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 14),
    axis.title = element_text(size = 12)
  )

ggsave("figures/himp_rewiring.pdf", plot = p, width = 6, height = 5, bg = "white")
