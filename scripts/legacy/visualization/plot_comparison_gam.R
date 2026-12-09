
pacman::p_load(Matrix, tidyverse, ggplot2, mgcv, scales)

# --- 1. BASELINE HIMP LOOCV ---
cat("Generating Baseline HIMP LOOCV...\n")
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
preds_himp <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M %*% y_curr)
  preds_himp[i] <- y_curr[target]
}

df_himp <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds_himp
)

cal_model_himp <- lm(Observed ~ Predicted - 1, data = df_himp)
df_himp$Calibrated_Pred <- predict(cal_model_himp, df_himp)
y_range_himp <- max(df_himp$Observed) - min(df_himp$Observed)
df_himp$PerNode_NRMSE <- abs(df_himp$Observed - df_himp$Calibrated_Pred) / y_range_himp
df_himp$Model <- "1. Linear Diffusion (Baseline)"

# --- 2. GRAPHSAGE ---
cat("Loading GraphSAGE OOB predictions...\n")
df_gnn <- read_csv("data/scratch/gnn_oob_predictions.csv", show_col_types = FALSE)
cal_model_gnn <- lm(Observed ~ Predicted - 1, data = df_gnn)
df_gnn$Calibrated_Pred <- predict(cal_model_gnn, df_gnn)
y_range_gnn <- max(df_gnn$Observed) - min(df_gnn$Observed)
df_gnn$PerNode_NRMSE <- abs(df_gnn$Observed - df_gnn$Calibrated_Pred) / y_range_gnn
df_gnn$Model <- "2. GraphSAGE + OmniPath (Advanced)"

# --- 3. COMBINE AND PLOT ---
cat("Combining data and generating comparative plot...\n")
df_all <- bind_rows(df_himp, df_gnn)

p <- ggplot(df_all, aes(x = Observed, y = PerNode_NRMSE, color = Model, fill = Model)) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), size = 1.5, alpha = 0.15) +
  theme_minimal(base_size = 15) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c("1. Linear Diffusion (Baseline)" = "#377eb8", "2. GraphSAGE + OmniPath (Advanced)" = "#e41a1c")) +
  scale_fill_manual(values = c("1. Linear Diffusion (Baseline)" = "#377eb8", "2. GraphSAGE + OmniPath (Advanced)" = "#e41a1c")) +
  labs(
    title = "Model Comparison: Error Distribution Across Fold Changes",
    subtitle = "GAM Curves of Normalized Absolute Error (NRMSE)",
    x = "Observed Node log2 Fold Change",
    y = "Per-Node NRMSE (% of Full Range)"
  ) +
  theme(
    legend.position = c(0.5, 0.9),
    legend.title = element_blank(),
    legend.background = element_rect(fill="white", color="white", alpha=0.8)
  )

ggsave("figures/model_comparison_gam.png", p, width = 9, height = 6, dpi=300)
cat("Plot saved to figures/model_comparison_gam.png\n")

