
pacman::p_load(Matrix, tidyverse)

cat("Loading stabilized HIMP network...\n")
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
active_genes <- names(y_obs)[active_idx]

P_A <- c("TIC10", "TRAIL", "DRD2", "AKT", "ERK", "FOXO3", "CLPP", "ONC201")
P_B <- readLines("data/scratch/top10_pathway_genes.txt")
bridge_nodes <- unique(c(P_A, P_B))
active_bridge_idx <- intersect(active_idx, unname(node_idx[bridge_nodes]))

cat(sprintf("Running directed LOOCV strictly on the %d active bridge nodes...\n", length(active_bridge_idx)))

preds_local <- numeric(length(active_bridge_idx))
for (i in seq_along(active_bridge_idx)) {
  target <- active_bridge_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M %*% y_curr)
  preds_local[i] <- y_curr[target]
}

obs_local <- y_obs[active_bridge_idx]
pearson_r <- cor(preds_local, obs_local, method = "pearson")
spearman_rho <- cor(preds_local, obs_local, method = "spearman")

cat(sprintf("Targeted Bridge Pearson r: %.4f\n", pearson_r))
cat(sprintf("Targeted Bridge Spearman rho: %.4f\n", spearman_rho))

plot_df <- data.frame(Gene = names(y_obs)[active_bridge_idx], Observed = obs_local, Predicted = preds_local)

library(ggplot2)
library(ggrepel)
p <- ggplot(plot_df, aes(x=Observed, y=Predicted, label=Gene)) +
  geom_point(color="#d95f02", alpha=0.7, size=3) +
  geom_smooth(method="lm", color="black", linetype="dashed", se=FALSE) +
  geom_text_repel(data=subset(plot_df, abs(Observed) > 0.5 | abs(Predicted) > 0.05), size=3.5, max.overlaps=15) +
  theme_minimal(base_size=14) +
  labs(title = "Directed LOOCV (Bridge Nodes Only)",
       subtitle = sprintf("Pearson r = %.4f | Spearman rho = %.4f", pearson_r, spearman_rho),
       x = "Observed logFC", y = "Predicted logFC")
       
ggsave("figures/bridge_local_loocv.png", p, width=7, height=6)
cat("Saved plot to figures/bridge_local_loocv.png\n")

