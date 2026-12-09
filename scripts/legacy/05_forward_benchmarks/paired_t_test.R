
pacman::p_load(Matrix, tidyverse)

# --- 1. BASELINE HIMP LOOCV ---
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

df_himp <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds_himp
)
cal_model_himp <- lm(Observed ~ Predicted - 1, data = df_himp)
df_himp$Calibrated_Pred <- predict(cal_model_himp, df_himp)
y_range_himp <- max(df_himp$Observed) - min(df_himp$Observed)
df_himp$NRMSE_Baseline <- abs(df_himp$Observed - df_himp$Calibrated_Pred) / y_range_himp

# --- 2. GRAPHSAGE ---
suppressMessages(df_gnn <- read_csv("data/scratch/gnn_oob_predictions.csv"))
cal_model_gnn <- lm(Observed ~ Predicted - 1, data = df_gnn)
df_gnn$Calibrated_Pred <- predict(cal_model_gnn, df_gnn)
y_range_gnn <- max(df_gnn$Observed) - min(df_gnn$Observed)
df_gnn$NRMSE_Advanced <- abs(df_gnn$Observed - df_gnn$Calibrated_Pred) / y_range_gnn

# --- 3. MERGE AND TEST ---
df_merged <- inner_join(df_himp %>% select(Gene, Observed, NRMSE_Baseline),
                        df_gnn %>% select(Gene, NRMSE_Advanced), by="Gene")

cat("==================================================\n")
cat("GLOBAL PAIRED T-TEST (All Active Nodes)\n")
cat("==================================================\n")
res_global <- t.test(df_merged$NRMSE_Advanced, df_merged$NRMSE_Baseline, paired = TRUE)
print(res_global)

df_extreme <- df_merged %>% filter(abs(Observed) >= 1.0)
cat("\n==================================================\n")
cat(sprintf("EXTREME NODES PAIRED T-TEST (|logFC| >= 1.0, N=%d)\n", nrow(df_extreme)))
cat("==================================================\n")
res_extreme <- t.test(df_extreme$NRMSE_Advanced, df_extreme$NRMSE_Baseline, paired = TRUE)
print(res_extreme)

df_bg <- df_merged %>% filter(abs(Observed) < 1.0)
cat("\n==================================================\n")
cat(sprintf("BACKGROUND NODES PAIRED T-TEST (|logFC| < 1.0, N=%d)\n", nrow(df_bg)))
cat("==================================================\n")
res_bg <- t.test(df_bg$NRMSE_Advanced, df_bg$NRMSE_Baseline, paired = TRUE)
print(res_bg)

