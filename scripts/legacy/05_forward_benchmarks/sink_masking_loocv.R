
pacman::p_load(Matrix, tidyverse, ggplot2, ggrepel)

cat("Loading stabilized HIMP network for Target/Sink Masking...\n")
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

P_A <- c("TIC10", "TRAIL", "DRD2", "AKT", "ERK", "FOXO3", "CLPP", "ONC201")
P_B <- readLines("data/scratch/top10_pathway_genes.txt")

active_P_B <- intersect(P_B, names(y_obs)[y_obs != 0])
target_idx <- unname(node_idx[active_P_B])

cat(sprintf("Performing Sink-Masking LOOCV exclusively on %d downstream pathway effectors...\n", length(target_idx)))
cat(sprintf("(Drug targets are permanently anchored to their true biological perturbations)\n"))

preds_sink <- numeric(length(target_idx))

for (i in seq_along(target_idx)) {
  target <- target_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0  # Mask the downstream target ONLY
  
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M %*% y_curr)
  preds_sink[i] <- y_curr[target]
}

obs_sink <- y_obs[target_idx]

pearson_r <- cor(preds_sink, obs_sink, method = "pearson")
spearman_rho <- cor(preds_sink, obs_sink, method = "spearman")

cat(sprintf("\n--- RESULTS ---\n"))
cat(sprintf("Targeted Sink Pearson r: %.4f\n", pearson_r))
cat(sprintf("Targeted Sink Spearman rho: %.4f\n", spearman_rho))

plot_df <- data.frame(Gene = names(y_obs)[target_idx], Observed = obs_sink, Predicted = preds_sink)

p <- ggplot(plot_df, aes(x=Observed, y=Predicted, label=Gene)) +
  geom_point(color="#1b9e77", alpha=0.8, size=3) +
  geom_smooth(method="lm", color="black", linetype="dashed", se=FALSE) +
  geom_text_repel(data=subset(plot_df, abs(Observed) > 0.3 | abs(Predicted) > 0.05), size=3.5, max.overlaps=15) +
  theme_minimal(base_size=14) +
  labs(title = "Target/Sink Masking Evaluation",
       subtitle = sprintf("Pathway Effectors Only | Pearson r = %.4f | Spearman rho = %.4f", pearson_r, spearman_rho),
       x = "Observed logFC", y = "Predicted logFC")
       
ggsave("figures/sink_masking_loocv.png", p, width=7, height=6)
cat("Saved plot to figures/sink_masking_loocv.png\n")

