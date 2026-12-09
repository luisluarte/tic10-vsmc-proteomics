
pacman::p_load(Matrix, tidyverse, ggplot2, ggrepel)

cat("Loading data...\n")
edges_df <- read_csv("data/scratch/himp_optimized_network.csv", show_col_types = FALSE)
de_res <- read_csv("data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

# Use optimized weights theta!
W <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], x = edges_df$theta, dims = c(N, N))
W <- W + t(W)
cs <- colSums(W)
cs[cs == 0] <- 1
M <- W %*% Diagonal(x = 1/cs)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

alpha_opt <- 0.315 # Fixed alpha

cat("Calculating LOOCV for HIMP optimized network...\n")
preds <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + alpha_opt * as.numeric(M %*% y_curr)
  preds[i] <- y_curr[target]
}

pearson_r <- cor(preds, y_obs[active_idx], method = "pearson")
spearman_rho <- cor(preds, y_obs[active_idx], method = "spearman")

plot_df <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds
)

p <- ggplot(plot_df, aes(x = Observed, y = Predicted)) +
  geom_point(alpha = 0.5, color = "darkred") +
  geom_smooth(method = "lm", color = "black", linetype = "dashed") +
  theme_minimal() +
  labs(
    title = "HIMP Pipeline LOOCV Performance",
    subtitle = sprintf("Pearson r = %.4f | Spearman rho = %.4f", pearson_r, spearman_rho),
    x = "Observed logFC",
    y = "Predicted (LOOCV) logFC"
  )

ggsave("figures/himp_loocv.png", p, width = 6, height = 5)
ggsave("figures/himp_loocv.pdf", p, width = 6, height = 5)
cat("Plot saved to figures/himp_loocv.png\n")

