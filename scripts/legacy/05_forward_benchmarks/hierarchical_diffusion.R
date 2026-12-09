
pacman::p_load(Matrix, tidyverse, igraph, ggplot2, mgcv, scales)

cat("Loading HIMP network and computing Louvain partitions...\n")
suppressMessages(himp_net <- read_csv("data/scratch/himp_optimized_network.csv"))

# Graph Partitioning
g <- graph_from_data_frame(himp_net[, c("ProtA", "ProtB", "theta")], directed=FALSE)
g <- simplify(g, remove.multiple = TRUE, remove.loops = TRUE, edge.attr.comb = "mean")
set.seed(42)
louvain_res <- cluster_louvain(g)

nodes <- V(g)$name
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)
part_vec <- membership(louvain_res)

# Adjacency matrix
W <- sparseMatrix(i = node_idx[himp_net$ProtA], j = node_idx[himp_net$ProtB], x = himp_net$theta, dims = c(N, N))

cat("Decomposing Adjacency into Intra-Process and Inter-Process Matrices...\n")
W_df <- summary(W)
same_part <- part_vec[W_df$i] == part_vec[W_df$j]

W_intra <- sparseMatrix(i = W_df$i[same_part], j = W_df$j[same_part], x = W_df$x[same_part], dims = c(N, N))
W_inter <- sparseMatrix(i = W_df$i[!same_part], j = W_df$j[!same_part], x = W_df$x[!same_part], dims = c(N, N))

# Column normalize
cs_intra <- colSums(W_intra); cs_intra[cs_intra == 0] <- 1
M_intra <- W_intra %*% Diagonal(x = 1/cs_intra)

cs_inter <- colSums(W_inter); cs_inter[cs_inter == 0] <- 1
M_inter <- W_inter %*% Diagonal(x = 1/cs_inter)

cs <- colSums(W); cs[cs == 0] <- 1
M_global <- W %*% Diagonal(x = 1/cs)

suppressMessages(de_res <- read_csv("data/DE_analysis.csv"))
de_res <- de_res %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)
y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

cat("Running Two-Stage Hierarchical LOOCV...\n")
alpha_intra <- 0.60 # High retention, fast local pooling
alpha_inter <- 0.20 # Slow cross-talk between compartments
alpha_global <- 0.315
preds_hierarchical <- numeric(length(active_idx))
preds_baseline <- numeric(length(active_idx))

for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  
  # 1. Baseline Global
  y_curr_base <- y_masked
  for (iter in 1:15) y_curr_base <- y_masked + alpha_global * as.numeric(M_global %*% y_curr_base)
  preds_baseline[i] <- y_curr_base[target]
  
  # 2. Hierarchical Stage 1: Intra-Process (Equilibration)
  y_intra <- y_masked
  for (iter in 1:15) y_intra <- y_masked + alpha_intra * as.numeric(M_intra %*% y_intra)
  
  # 3. Hierarchical Stage 2: Inter-Process (Transmission)
  y_inter <- y_intra
  for (iter in 1:15) y_inter <- y_intra + alpha_inter * as.numeric(M_inter %*% y_inter)
  
  preds_hierarchical[i] <- y_inter[target]
}

# Evaluate
df <- data.frame(
  Gene = names(y_obs)[active_idx],
  Observed = y_obs[active_idx],
  Pred_Base = preds_baseline,
  Pred_Hier = preds_hierarchical
)

cal_base <- lm(Observed ~ Pred_Base - 1, data = df)
cal_hier <- lm(Observed ~ Pred_Hier - 1, data = df)
df$Cal_Base <- predict(cal_base, df)
df$Cal_Hier <- predict(cal_hier, df)

y_range <- max(df$Observed) - min(df$Observed)
df$NRMSE_Base <- abs(df$Observed - df$Cal_Base) / y_range
df$NRMSE_Hier <- abs(df$Observed - df$Cal_Hier) / y_range

cat("==================================================\n")
cat("HIERARCHICAL MODEL EVALUATION\n")
cat("==================================================\n")

cat("\n[Paired T-Test: Hierarchical vs Global Baseline]\n")
cat("EXTREME NODES (|logFC| >= 1.0):\n")
df_ext <- df %>% filter(abs(Observed) >= 1.0)
print(t.test(df_ext$NRMSE_Hier, df_ext$NRMSE_Base, paired = TRUE))

cat("BACKGROUND NODES (|logFC| < 1.0):\n")
df_bg <- df %>% filter(abs(Observed) < 1.0)
print(t.test(df_bg$NRMSE_Hier, df_bg$NRMSE_Base, paired = TRUE))

df_plot <- bind_rows(
  df %>% select(Observed, NRMSE = NRMSE_Base) %>% mutate(Model = "Standard Global Diffusion (Baseline)"),
  df %>% select(Observed, NRMSE = NRMSE_Hier) %>% mutate(Model = "Two-Stage Hierarchical Diffusion")
)

p <- ggplot(df_plot, aes(x = Observed, y = NRMSE, color = Model, fill = Model)) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), size = 1.5, alpha = 0.15) +
  theme_minimal(base_size = 15) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c("Standard Global Diffusion (Baseline)" = "#377eb8", "Two-Stage Hierarchical Diffusion" = "#984ea3")) +
  scale_fill_manual(values = c("Standard Global Diffusion (Baseline)" = "#377eb8", "Two-Stage Hierarchical Diffusion" = "#984ea3")) +
  labs(
    title = "Hierarchical Diffusion vs Global Diffusion",
    subtitle = "Intra-process equilibration followed by Inter-process transmission",
    x = "Observed Node log2 Fold Change",
    y = "Per-Node NRMSE (% of Full Range)"
  ) +
  theme(
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.background = element_rect(fill="white", color="white", alpha=0.8)
  )

ggsave("figures/hierarchical_gam.png", p, width = 9, height = 6, dpi=300)
cat("Plot saved to figures/hierarchical_gam.png\n")

