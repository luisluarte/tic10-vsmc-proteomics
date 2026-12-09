
pacman::p_load(Matrix, tidyverse, parallel)

cat("==============================================================================\n")
cat("Loading Base Network and OmniPath TF-Target\n")
cat("==============================================================================\n")

edges_df <- read_rds("SPINE/data/spine_edges_scored.rds") %>%
  select(ProtA, ProtB, p_ij) %>%
  mutate(theta = p_ij, EdgeType = "Physical")

edges_rev <- edges_df %>% rename(ProtA = ProtB, ProtB = ProtA)
edges_df <- bind_rows(edges_df, edges_rev) %>% distinct(ProtA, ProtB, .keep_all = TRUE)

op_df <- read_tsv("data/omnipath_dorothea.tsv", show_col_types = FALSE)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
tf_edges <- op_df %>% 
  filter(dorothea_level %in% c("A", "B")) %>%
  select(ProtA = source_genesymbol, ProtB = target_genesymbol, is_stimulation, is_inhibition) %>%
  drop_na() %>%
  filter(ProtA %in% nodes & ProtB %in% nodes) %>%
  mutate(
    p_ij = 0.9,
    sign = case_when(
      is_stimulation == 1 & is_inhibition == 0 ~ 1,
      is_stimulation == 0 & is_inhibition == 1 ~ -1,
      TRUE ~ 1
    ),
    theta = p_ij * sign,
    EdgeType = "TF-Target"
  ) %>%
  select(ProtA, ProtB, p_ij, theta, EdgeType)

cat(sprintf("Found %d high-confidence, directed TF-Target regulatory edges.\n", nrow(tf_edges)))

edges_df <- bind_rows(tf_edges, edges_df) %>% 
  distinct(ProtA, ProtB, .keep_all = TRUE)

N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)
cat(sprintf("Final Network: %d nodes, %d edges\n", N, nrow(edges_df)))

de_res <- read_csv("data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)
y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

P_A <- c("TIC10", "TRAIL", "DRD2", "AKT", "ERK", "FOXO3", "CLPP", "ONC201")
P_B <- readLines("data/scratch/top10_pathway_genes.txt")
bridge_idx <- which((edges_df$ProtA %in% P_A & edges_df$ProtB %in% P_B) | 
                    (edges_df$ProtA %in% P_B & edges_df$ProtB %in% P_A))

cat(sprintf("Optimizing %d Bridge Edges...\n", length(bridge_idx)))

loss_function_logcosh <- function(params, current_edges, target_idx, alpha_val) {
  p_vals <- params
  W_temp <- sparseMatrix(i = node_idx[current_edges$ProtA], j = node_idx[current_edges$ProtB], 
                         x = current_edges$theta, dims = c(N, N))
  
  for (k in seq_along(target_idx)) {
    idx <- target_idx[k]
    i_idx <- node_idx[current_edges$ProtA[idx]]
    j_idx <- node_idx[current_edges$ProtB[idx]]
    w_val <- current_edges$p_ij[idx] * p_vals[k]
    W_temp[i_idx, j_idx] <- w_val
  }
  
  cs <- colSums(W_temp)
  cs[cs == 0] <- 1
  M <- W_temp %*% Diagonal(x = 1/cs)
  
  preds <- numeric(length(active_idx))
  for (i in seq_along(active_idx)) {
    target <- active_idx[i]
    y_masked <- y_obs
    y_masked[target] <- 0
    y_curr <- y_masked
    for (iter in 1:15) y_curr <- y_masked + alpha_val * as.numeric(M %*% y_curr)
    preds[i] <- y_curr[target]
  }
  
  obs <- y_obs[active_idx]
  denom <- sum(preds^2)
  if (denom == 0) return(1000)
  c_scale <- sum(preds * obs) / denom
  preds_scaled <- preds * c_scale
  
  diff <- preds_scaled - obs
  logcosh <- ifelse(abs(diff) < 15, log(cosh(diff)), abs(diff) - log(2))
  
  loss <- sum(logcosh)
  if (is.na(loss)) return(1000)
  return(loss)
}

cat("Running L-BFGS-B Optimization with Scale-Invariant Log-Cosh Loss on 32 cores...\n")
library(optimParallel)
cl <- makeCluster(32)
setDefaultCluster(cl)
clusterExport(cl, c("N", "node_idx", "y_obs", "active_idx", "loss_function_logcosh"))
clusterEvalQ(cl, { library(Matrix) })

opt_lvl1 <- optimParallel(
  par = edges_df$theta[bridge_idx],
  fn = loss_function_logcosh,
  current_edges = edges_df,
  target_idx = bridge_idx,
  alpha_val = 0.315,
  method = "L-BFGS-B",
  lower = rep(0.01, length(bridge_idx)),
  upper = rep(0.99, length(bridge_idx)),
  control = list(maxit = 15) 
)
stopCluster(cl)

Theta_opt <- opt_lvl1$par
edges_df$theta[bridge_idx] <- Theta_opt

cat("\nOptimization Complete!\n")
cat(sprintf("Final Log-Cosh Loss: %.4f\n", opt_lvl1$value))

W_final <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], 
                        x = edges_df$theta, dims = c(N, N))
cs <- colSums(W_final)
cs[cs == 0] <- 1
M_final <- W_final %*% Diagonal(x = 1/cs)

preds <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  y_curr <- y_masked
  for (iter in 1:15) y_curr <- y_masked + 0.315 * as.numeric(M_final %*% y_curr)
  preds[i] <- y_curr[target]
}

pearson_r <- cor(preds, y_obs[active_idx], method = "pearson")
spearman_rho <- cor(preds, y_obs[active_idx], method = "spearman")

cat(sprintf("New Pearson r: %.4f\n", pearson_r))
cat(sprintf("New Spearman rho: %.4f\n", spearman_rho))


