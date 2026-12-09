
pacman::p_load(Matrix, tidyverse, ggplot2, mgcv, zoo)

cat("Loading stabilized HIMP network for LOOCV...\n")
himp_net <- read_csv("data/scratch/himp_optimized_network.csv", show_col_types = FALSE)
nodes <- unique(c(himp_net$ProtA, himp_net$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W <- sparseMatrix(i = node_idx[himp_net$ProtA], j = node_idx[himp_net$ProtB], x = himp_net$theta, dims = c(N, N))
cs <- colSums(W)
cs[cs == 0] <- 1
M <- W %*% Diagonal(x = 1/cs)

de_res <- read_csv("data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)
y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

active_idx <- which(y_obs != 0)

cat(sprintf("Performing Global LOOCV on %d active nodes...\n", length(active_idx)))

preds <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M %*% y_curr)
  preds[i] <- y_curr[target]
}

res_df <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds
)

cat("Calculating Rolling Spearman Correlation...\n")
res_df <- res_df %>% arrange(Observed)

window_size <- 100
rolling_spearman <- rollapply(1:nrow(res_df), width = window_size, FUN = function(idx) {
  cor(res_df$Observed[idx], res_df$Predicted[idx], method = "spearman")
}, fill = NA, align = "center")

res_df$Rolling_Spearman <- rolling_spearman

plot_df <- res_df %>% filter(!is.na(Rolling_Spearman))

cat("Fitting GAM curve and plotting...\n")
p <- ggplot(plot_df, aes(x = Observed, y = Rolling_Spearman)) +
  geom_point(alpha = 0.3, color = "#2c7bb6", size = 2) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), color = "#d7191c", fill = "#fdae61", size = 1.2, alpha = 0.3) +
  theme_minimal(base_size = 14) +
  geom_hline(yintercept = cor(res_df$Observed, res_df$Predicted, method="spearman"), linetype="dashed", color="black") +
  labs(
    title = "Predictive Accuracy vs. Node Fold Change",
    subtitle = sprintf("Rolling LOOCV Spearman \u03c1 (Window = %d) | Dashed = Global Average", window_size),
    x = "Observed Node log2 Fold Change",
    y = "LOOCV Spearman \u03c1"
  )

ggsave("figures/rolling_spearman_gam.png", p, width = 8, height = 6, dpi=300)
cat("Plot saved to figures/rolling_spearman_gam.png\n")

