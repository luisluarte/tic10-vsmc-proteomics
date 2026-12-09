# ==============================================================================
# S.P.I.N.E. Framework - Phase 5: TIC10 Target Network Optimization
# ==============================================================================
pacman::p_load(
  tidyverse,
  Matrix
)

setwd(this.path::here())

# Load Scored Edges and DE data
cat("Loading graph structures and TIC10 theoretical targets...\n")
edges_df <- read_rds("../../data/SPINE/spine_edges_partitioned.rds")
de_res <- read_csv("../../data/DE_analysis.csv", show_col_types = FALSE) %>%
  distinct(ID, logFC) %>%
  rename(SYMBOL = ID)

# TIC10 (ONC201) Core Target & Downstream Mediators List
tic10_targets <- c("DRD2", "CLPP", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1")

# 1. Isolate the Sub-graph Edges
# Find all edges where at least one node is a TIC10 target
target_edges <- which(edges_df$ProtA %in% tic10_targets | edges_df$ProtB %in% tic10_targets)
# TESTING: Bound to 10 edges to prevent massive gradient calculation times
target_edges <- target_edges[1:min(10, length(target_edges))]
cat("Identified", length(target_edges), "edges connected directly to TIC10 targets (Filtered for Test).\n")

if (length(target_edges) == 0) {
  stop("No TIC10 target edges found in the active active graph. Ensure targets passed FDR threshold.")
}

# 2. Setup Base Matrices
nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W_base <- sparseMatrix(
  i = node_idx[edges_df$ProtA],
  j = node_idx[edges_df$ProtB],
  x = edges_df$p_ij,
  dims = c(N, N)
)
W_base <- W_base + t(W_base)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

alpha <- 0.7
I <- Diagonal(N)

# Diffusion closure function for optimizer
loss_function <- function(p_optim) {
  W_temp <- W_base
  
  # Inject optimized parameters back into symmetric matrix
  for (k in seq_along(target_edges)) {
    idx <- target_edges[k]
    i_idx <- node_idx[edges_df$ProtA[idx]]
    j_idx <- node_idx[edges_df$ProtB[idx]]
    
    W_temp[i_idx, j_idx] <- p_optim[k]
    W_temp[j_idx, i_idx] <- p_optim[k]
  }
  
  cs <- colSums(W_temp)
  cs[cs == 0] <- 1
  M_mat <- W_temp %*% Diagonal(x = 1/cs)
  
  y_pred <- as.numeric(solve(I - alpha * M_mat, y_obs))
  mse <- mean((y_pred - y_obs)^2)
  return(mse)
}

# 3. Gradient Optimization
# Starting parameters are the baseline STRING probabilities
p_start <- edges_df$p_ij[target_edges]

cat("Starting optimizer on", length(p_start), "target edges (L-BFGS-B bounded [0,1])...\n")
opt_res <- optim(
  par = p_start,
  fn = loss_function,
  method = "L-BFGS-B",
  lower = rep(0, length(p_start)),
  upper = rep(1, length(p_start)),
  control = list(trace = 1, maxit = 50) # limited max iters for safety
)

# 4. Detect Significant Rewiring
# Compare optimized interaction probabilities to baseline STRING probabilities
tic10_rewiring_df <- edges_df[target_edges, ] %>%
  mutate(
    baseline_p_ij = p_ij,
    optimized_p_ij = opt_res$par,
    delta_p = optimized_p_ij - baseline_p_ij,
    # Tag edge as strongly induced (+0.3) or suppressed (-0.3)
    rewiring_status = case_when(
      delta_p >= 0.3 ~ "Induced Interaction",
      delta_p <= -0.3 ~ "Suppressed Interaction",
      TRUE ~ "Stable"
    )
  ) %>%
  select(ProtA, ProtB, baseline_p_ij, optimized_p_ij, delta_p, rewiring_status, edge_type, W_AB) %>%
  arrange(desc(abs(delta_p)))

write_csv(tic10_rewiring_df, "../../data/SPINE/tic10_rewiring_results.csv")

cat("\nPhase 5 Complete!\n")
cat("Found", sum(tic10_rewiring_df$rewiring_status != "Stable"), "significantly rewired interactions.\n")
cat("Results saved to data/tic10_rewiring_results.csv\n")
