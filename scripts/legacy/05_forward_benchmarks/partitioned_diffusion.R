
pacman::p_load(Matrix, tidyverse, igraph, ggplot2, mgcv, scales)

cat("Loading HIMP network and computing Louvain partitions...\n")
suppressMessages(himp_net <- read_csv("data/scratch/himp_optimized_network.csv"))

g <- graph_from_data_frame(himp_net[, c("ProtA", "ProtB", "theta")], directed=FALSE)
g <- simplify(g, remove.multiple = TRUE, remove.loops = TRUE, edge.attr.comb = "mean")
set.seed(42)
louvain_res <- cluster_louvain(g)
membership_df <- data.frame(Gene = V(g)$name, Partition = as.character(membership(louvain_res)))
cat(sprintf("Network partitioned into %d topological communities.\n", length(unique(membership_df$Partition))))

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

cat("Running Baseline Linear LOOCV...\n")
preds_himp <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M %*% y_curr)
  preds_himp[i] <- y_curr[target]
}

df <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Predicted = preds_himp
)
df <- df %>% left_join(membership_df, by = "Gene")
df$Partition[is.na(df$Partition)] <- "Unknown"

y_range <- max(df$Observed) - min(df$Observed)

cal_global <- lm(Observed ~ Predicted - 1, data = df)
df$Global_Calibrated <- predict(cal_global, df)
df$NRMSE_Global <- abs(df$Observed - df$Global_Calibrated) / y_range

cat("Applying Multi-Scale Partition Calibration (Robust >= 10 nodes)...\n")
df <- df %>% 
  group_by(Partition) %>%
  mutate(
    Partition_Scale = {
      if(length(Observed) >= 10 && sum(abs(Observed)) > 1e-6 && sum(abs(Predicted)) > 1e-6) {
        coef(lm(Observed ~ Predicted - 1))[1]
      } else {
        coef(cal_global)[1]
      }
    },
    Partition_Calibrated = Predicted * Partition_Scale
  ) %>%
  ungroup()

df$Partition_Calibrated <- ifelse(is.na(df$Partition_Calibrated), df$Global_Calibrated, df$Partition_Calibrated)
df$NRMSE_Partitioned <- abs(df$Observed - df$Partition_Calibrated) / y_range

global_rmse <- sqrt(mean((df$Observed - df$Partition_Calibrated)^2))
global_nrmse <- global_rmse / y_range

cat("==================================================\n")
cat("PARTITIONED MODEL EVALUATION\n")
cat("==================================================\n")
cat(sprintf("New Global NRMSE: %.2f%%\n", global_nrmse * 100))

cat("\n[Paired T-Test: Partitioned vs Global Baseline]\n")
cat("EXTREME NODES (|logFC| >= 1.0):\n")
df_ext <- df %>% filter(abs(Observed) >= 1.0)
print(t.test(df_ext$NRMSE_Partitioned, df_ext$NRMSE_Global, paired = TRUE))

cat("BACKGROUND NODES (|logFC| < 1.0):\n")
df_bg <- df %>% filter(abs(Observed) < 1.0)
print(t.test(df_bg$NRMSE_Partitioned, df_bg$NRMSE_Global, paired = TRUE))

df_plot <- bind_rows(
  df %>% select(Observed, NRMSE = NRMSE_Global) %>% mutate(Model = "Global Calibration (Baseline)"),
  df %>% select(Observed, NRMSE = NRMSE_Partitioned) %>% mutate(Model = "Partitioned Calibration (Louvain)")
)

p <- ggplot(df_plot, aes(x = Observed, y = NRMSE, color = Model, fill = Model)) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), size = 1.5, alpha = 0.15) +
  theme_minimal(base_size = 15) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c("Global Calibration (Baseline)" = "#377eb8", "Partitioned Calibration (Louvain)" = "#4daf4a")) +
  scale_fill_manual(values = c("Global Calibration (Baseline)" = "#377eb8", "Partitioned Calibration (Louvain)" = "#4daf4a")) +
  labs(
    title = "Partitioned Diffusion vs Global Baseline",
    subtitle = "Independently calibrating Louvain communities",
    x = "Observed Node log2 Fold Change",
    y = "Per-Node NRMSE (% of Full Range)"
  ) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.background = element_rect(fill="white", color="white", alpha=0.8)
  )

ggsave("figures/partitioned_gam.png", p, width = 9, height = 6, dpi=300)
cat("Plot saved to figures/partitioned_gam.png\n")

