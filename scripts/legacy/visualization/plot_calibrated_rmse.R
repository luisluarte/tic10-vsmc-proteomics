
pacman::p_load(Matrix, tidyverse, ggplot2, mgcv)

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

cat("Performing Zero-Intercept Scale Calibration...\n")
# Calibrate to match global variance while enforcing 0 remains 0
cal_model <- lm(Observed ~ Predicted - 1, data = res_df)
res_df$Calibrated_Pred <- predict(cal_model, res_df)
scale_factor <- coef(cal_model)[1]

# Per-node RMSE is simply the Absolute Error per node: sqrt((obs - pred)^2)
res_df$PerNode_RMSE <- abs(res_df$Observed - res_df$Calibrated_Pred)

global_rmse <- sqrt(mean((res_df$Observed - res_df$Calibrated_Pred)^2))
cat(sprintf("Global Calibrated RMSE: %.4f\n", global_rmse))

cat("Fitting GAM curve and plotting...\n")
p <- ggplot(res_df, aes(x = Observed, y = PerNode_RMSE)) +
  geom_point(alpha = 0.3, color = "#7570b3", size = 2) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), color = "#d95f02", fill = "#e6ab02", size = 1.2, alpha = 0.3) +
  theme_minimal(base_size = 14) +
  labs(
    title = "Calibrated Per-Node RMSE vs. Node Fold Change",
    subtitle = sprintf("Global Calibrated RMSE = %.4f | Optimal Scale Factor = %.1fx", global_rmse, scale_factor),
    x = "Observed Node log2 Fold Change",
    y = "Calibrated Per-Node RMSE (Absolute Error)"
  )

ggsave("figures/calibrated_rmse_gam.png", p, width = 8, height = 6, dpi=300)
cat("Plot saved to figures/calibrated_rmse_gam.png\n")

