pacman::p_load(Matrix, tidyverse, doParallel, optimParallel)

cat("Loading network and DE data...\n")
edges_df <- read_rds('SPINE/data/spine_edges_scored.rds')
de_res <- read_csv('data/DE_analysis.csv', show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

tic10_targets <- c("DRD2", "CLPP", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1")
target_edges <- which(edges_df$ProtA %in% tic10_targets | edges_df$ProtB %in% tic10_targets)
# Take top 30 edges connected to targets to keep optimization fast
num_edges <- min(30, length(target_edges))
target_edges <- target_edges[1:num_edges]
cat(sprintf("Optimizing alpha + %d targeted edges using optimParallel...\n", num_edges))

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W_base <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], x = edges_df$p_ij, dims = c(N, N))
W_base <- W_base + t(W_base)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

I <- Diagonal(N)

# The loss function: params = c(alpha, p_1, p_2, ..., p_k)
loss_function <- function(params) {
  alpha_val <- params[1]
  p_edges <- params[-1]
  
  # Log to file to debug hangs
  cat(sprintf("%.4f\n", alpha_val), file="data/scratch/lbfgs_progress.txt", append=TRUE)
  
  W_temp <- W_base
  
  # Inject edge probabilities
  for (k in seq_along(target_edges)) {
    idx <- target_edges[k]
    i_idx <- node_idx[edges_df$ProtA[idx]]
    j_idx <- node_idx[edges_df$ProtB[idx]]
    W_temp[i_idx, j_idx] <- p_edges[k]
    W_temp[j_idx, i_idx] <- p_edges[k]
  }
  
  cs <- colSums(W_temp)
  cs[cs == 0] <- 1
  M_mat <- W_temp %*% Diagonal(x = 1/cs)
  
  # Power Iteration LOOCV (Bypasses matrix inversion hangs)
  preds <- numeric(length(active_idx))
  for (i in seq_along(active_idx)) {
    target <- active_idx[i]
    y_masked <- y_obs
    y_masked[target] <- 0
    
    y_curr <- y_masked
    for(iter in 1:15) {
      y_curr <- y_masked + alpha_val * as.numeric(M_mat %*% y_curr)
    }
    preds[i] <- y_curr[target]
  }
  
  # We optimize Pearson (differentiable), but our goal is to maximize prediction power
  # Loss = -Pearson (to minimize)
  r_val <- suppressWarnings(cor(preds, y_obs[active_idx], method = "pearson"))
  if (is.na(r_val)) return(1)
  
  return(-r_val)
}

# Initial parameters
init_alpha <- 0.3
init_edges <- edges_df$p_ij[target_edges]
params_start <- c(init_alpha, init_edges)

# Bounds
lower_bounds <- c(0.01, rep(0, num_edges))
upper_bounds <- c(0.99, rep(1, num_edges))

# Baseline Evaluation
base_loss <- loss_function(params_start)
cat(sprintf("Baseline LOOCV Pearson r: %.4f\n", -base_loss))

# Optimization
cat("Running optimParallel (calculating finite-difference gradients on 32 cores)...\n")
cl <- makeCluster(32)
setDefaultCluster(cl)
clusterExport(cl, c("target_edges", "edges_df", "node_idx", "W_base", "I", "active_idx", "y_obs", "num_edges", "N"))
clusterEvalQ(cl, {
  library(Matrix)
})

opt_res <- optimParallel(
  par = params_start,
  fn = loss_function,
  method = "L-BFGS-B",
  lower = lower_bounds,
  upper = upper_bounds,
  control = list(trace = 1, maxit = 30)
)
stopCluster(cl)

# Extract optimized parameters
opt_alpha <- opt_res$par[1]
opt_edges <- opt_res$par[-1]

cat(sprintf("\n--- OPTIMIZATION COMPLETE ---\n"))
cat(sprintf("Optimized Alpha: %.4f\n", opt_alpha))

# Evaluate final Spearman & Pearson
W_temp <- W_base
for (k in seq_along(target_edges)) {
  idx <- target_edges[k]
  i_idx <- node_idx[edges_df$ProtA[idx]]
  j_idx <- node_idx[edges_df$ProtB[idx]]
  W_temp[i_idx, j_idx] <- opt_edges[k]
  W_temp[j_idx, i_idx] <- opt_edges[k]
}
cs <- colSums(W_temp)
cs[cs == 0] <- 1
M_mat <- W_temp %*% Diagonal(x = 1/cs)

preds <- numeric(length(active_idx))
for (i in seq_along(active_idx)) {
  target <- active_idx[i]
  y_masked <- y_obs
  y_masked[target] <- 0
  
  y_curr <- y_masked
  for(iter in 1:15) {
    y_curr <- y_masked + opt_alpha * as.numeric(M_mat %*% y_curr)
  }
  preds[i] <- y_curr[target]
}

final_r <- cor(preds, y_obs[active_idx], method = "pearson")
final_rho <- cor(preds, y_obs[active_idx], method = "spearman")

cat(sprintf("Final LOOCV Pearson r: %.4f\n", final_r))
cat(sprintf("Final LOOCV Spearman rho: %.4f\n", final_rho))

# Save Rewiring results
rewire_df <- data.frame(
  ProtA = edges_df$ProtA[target_edges],
  ProtB = edges_df$ProtB[target_edges],
  Baseline_p = init_edges,
  Optimized_p = opt_edges,
  Delta = opt_edges - init_edges
) %>% arrange(desc(abs(Delta)))

write_csv(rewire_df, "data/scratch/lbfgs_rewiring_results.csv")
cat("Rewiring deltas saved to scratch/lbfgs_rewiring_results.csv\n")
