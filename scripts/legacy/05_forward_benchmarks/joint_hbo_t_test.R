
pacman::p_load(Matrix, tidyverse)

# 1. Baseline HIMP
suppressMessages(himp_net <- read_csv("data/scratch/himp_optimized_network.csv"))
nodes <- unique(c(himp_net$ProtA, himp_net$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W <- sparseMatrix(i = node_idx[himp_net$ProtA], j = node_idx[himp_net$ProtB], x = himp_net$theta, dims = c(N, N))
cs <- colSums(W)
cs[cs == 0] <- 1
M <- W %*% Diagonal(x = 1/cs)

suppressMessages(de_res <- read_csv("data/DE_analysis.csv"))
de_res <- de_res %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)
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

df_base <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds_himp
)
cal_base <- lm(Observed ~ Predicted - 1, data = df_base)
df_base$Calibrated_Pred <- predict(cal_base, df_base)
y_range <- max(df_base$Observed) - min(df_base$Observed)
df_base$NRMSE_Base <- abs(df_base$Observed - df_base$Calibrated_Pred) / y_range

# 2. Joint HBO Data
suppressMessages(df_hbo <- read_csv("data/scratch/joint_hbo_predictions.csv"))
cal_hbo <- lm(Observed ~ Predicted - 1, data = df_hbo)
df_hbo$Calibrated_Pred <- predict(cal_hbo, df_hbo)
df_hbo$NRMSE_HBO <- abs(df_hbo$Observed - df_hbo$Calibrated_Pred) / y_range

# 3. Merge & Test
df_merged <- inner_join(df_base %>% select(Gene, Observed, NRMSE_Base),
                        df_hbo %>% select(Gene, NRMSE_HBO), by="Gene")

cat("==================================================\n")
cat(sprintf("GLOBAL PAIRED T-TEST (All Active Nodes, N=%d)\n", nrow(df_merged)))
cat("==================================================\n")
print(t.test(df_merged$NRMSE_HBO, df_merged$NRMSE_Base, paired = TRUE))

df_ext <- df_merged %>% filter(abs(Observed) >= 1.0)
cat("\n==================================================\n")
cat(sprintf("EXTREME NODES PAIRED T-TEST (|logFC| >= 1.0, N=%d)\n", nrow(df_ext)))
cat("==================================================\n")
print(t.test(df_ext$NRMSE_HBO, df_ext$NRMSE_Base, paired = TRUE))

df_bg <- df_merged %>% filter(abs(Observed) < 1.0)
cat("\n==================================================\n")
cat(sprintf("BACKGROUND NODES PAIRED T-TEST (|logFC| < 1.0, N=%d)\n", nrow(df_bg)))
cat("==================================================\n")
print(t.test(df_bg$NRMSE_HBO, df_bg$NRMSE_Base, paired = TRUE))

cat("\n==================================================\n")
cat(sprintf("OVERALL NRMSE\n"))
cat("==================================================\n")
rmse_base <- sqrt(mean((df_base$Observed - df_base$Calibrated_Pred)^2))
rmse_hbo <- sqrt(mean((df_hbo$Observed - df_hbo$Calibrated_Pred)^2))
cat(sprintf("Baseline NRMSE: %.3f%%\n", (rmse_base / y_range) * 100))
cat(sprintf("Joint HBO NRMSE: %.3f%%\n", (rmse_hbo / y_range) * 100))

