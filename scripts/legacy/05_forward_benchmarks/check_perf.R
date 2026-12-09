pacman::p_load(Matrix, tidyverse)
de_res <- read_csv("data/DE_analysis.csv", show_col_types=F) %>% distinct(ID, logFC) %>% rename(SYMBOL=ID)

# Linear Baseline
edges_lin <- read_rds('data/SPINE/spine_edges_scored.rds')
nodes_lin <- unique(c(edges_lin$ProtA, edges_lin$ProtB))
node_idx_lin <- setNames(seq_along(nodes_lin), nodes_lin)
W_lin <- sparseMatrix(i=node_idx_lin[edges_lin$ProtA], j=node_idx_lin[edges_lin$ProtB], x=edges_lin$p_ij, dims=c(length(nodes_lin), length(nodes_lin)))
W_lin <- W_lin + t(W_lin)
cs_lin <- colSums(W_lin); cs_lin[cs_lin==0] <- 1
M_lin <- W_lin %*% Diagonal(x=1/cs_lin)

y_obs <- numeric(length(nodes_lin))
names(y_obs) <- nodes_lin
matched <- intersect(nodes_lin, de_res$SYMBOL)
y_obs[matched] <- de_res$logFC[match(matched, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

alpha_opt <- 0.315
preds_lin <- numeric(length(active_idx))
for(i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs; y_masked[target] <- 0; y_curr <- y_masked
  for(iter in 1:15) y_curr <- y_masked + alpha_opt * as.numeric(M_lin %*% y_curr)
  preds_lin[i] <- y_curr[target]
}
cat("Linear Pearson r: ", cor(preds_lin, y_obs[active_idx]), "\n")

# HIMP
edges_himp <- read_csv("data/scratch/himp_optimized_network.csv", show_col_types=F)
W_himp <- sparseMatrix(i=node_idx_lin[edges_himp$ProtA], j=node_idx_lin[edges_himp$ProtB], x=edges_himp$theta, dims=c(length(nodes_lin), length(nodes_lin)))
W_himp <- W_himp + t(W_himp)
cs_himp <- colSums(W_himp); cs_himp[cs_himp==0] <- 1
M_himp <- W_himp %*% Diagonal(x=1/cs_himp)

preds_himp <- numeric(length(active_idx))
for(i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs; y_masked[target] <- 0; y_curr <- y_masked
  for(iter in 1:15) y_curr <- y_masked + alpha_opt * as.numeric(M_himp %*% y_curr)
  preds_himp[i] <- y_curr[target]
}
cat("HIMP Pearson r: ", cor(preds_himp, y_obs[active_idx]), "\n")
