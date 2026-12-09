# ==============================================================================
# HIMP Pipeline: Hierarchical Iterative Message-Passing Network Rewiring
# ==============================================================================

pacman::p_load(Matrix, tidyverse, doParallel, optimParallel, cmaes, fgsea, igraph)

cat("==============================================================================\n")
cat("Phase 1: Initialization & Static Masking\n")
cat("==============================================================================\n")

# Load Network and DE results
edges_df <- read_rds('SPINE/data/spine_edges_scored.rds')
de_res <- read_csv('data/DE_analysis.csv', show_col_types = FALSE) %>% distinct(ID, .keep_all = TRUE) %>% rename(SYMBOL = ID) %>% dplyr::select(SYMBOL, logFC, adj.P.Val)

# Calculate LESI (Local Empirical Stability Index) = -log10(adj.P.Val)
de_res <- de_res %>% mutate(LESI = -log10(adj.P.Val + 1e-300))

# Map Empirical Data to Edges
edges_df <- edges_df %>% dplyr::select(ProtA, ProtB, p_ij) %>%
  left_join(de_res, by = c("ProtA" = "SYMBOL")) %>% rename(FC_A = logFC, LESI_A = LESI) %>%
  left_join(de_res, by = c("ProtB" = "SYMBOL")) %>% rename(FC_B = logFC, LESI_B = LESI) %>%
  replace_na(list(FC_A = 0, FC_B = 0, LESI_A = 1, LESI_B = 1))

# Empirical Biological Severity: W_ij
edges_df <- edges_df %>% mutate(W_ij = FC_A * FC_B * LESI_A * LESI_B)

# Initial Dynamic Weights Theta^(0)
edges_df <- edges_df %>% mutate(theta = p_ij)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

cat(sprintf("Network Loaded: %d nodes, %d edges\n", N, nrow(edges_df)))

cat("\n==============================================================================\n")
cat("Phase 3: Bipartite Bridge Filter Definition\n")
cat("==============================================================================\n")

# Source Module: Known TIC10/ONC201 Drug Targets and key systemic mediators
P_A <- c("DRD2", "CLPP", "ATF4", "DDIT3", "FOXO3", "TNFSF10", "AKT1", "MAPK1")

# Sink Module: Top 10 Enriched Pathways (Loaded from scratch)
P_B <- readLines('scratch/top10_pathway_genes.txt')

# Extract Bridge Edges (Source <-> Sink)
bridge_idx <- which((edges_df$ProtA %in% P_A & edges_df$ProtB %in% P_B) | 
                    (edges_df$ProtB %in% P_A & edges_df$ProtA %in% P_B))

# Filter by Physical Prior and Severity Variance Threshold (tau)
tau <- quantile(abs(edges_df$W_ij[bridge_idx]), 0.5, na.rm=TRUE) # Top 50% most severe bridge edges
bridge_idx <- bridge_idx[abs(edges_df$W_ij[bridge_idx]) > tau]

cat(sprintf("Isolated %d severe bipartite bridge edges connecting Drug Targets to Top 10 Pathways.\n", length(bridge_idx)))


cat("\n==============================================================================\n")
cat("Phase 2: Level I Micro-Scale Optimization (Linear Diffusion L-BFGS-B)\n")
cat("==============================================================================\n")

loss_function_lvl1 <- function(params, current_edges, target_idx, alpha_val) {
  p_vals <- params
  W_temp <- sparseMatrix(i = node_idx[current_edges$ProtA], j = node_idx[current_edges$ProtB], 
                         x = current_edges$theta, dims = c(N, N))
  W_temp <- W_temp + t(W_temp)
  
  for (k in seq_along(target_idx)) {
    idx <- target_idx[k]
    i_idx <- node_idx[current_edges$ProtA[idx]]
    j_idx <- node_idx[current_edges$ProtB[idx]]
    w_val <- current_edges$p_ij[idx] * p_vals[k]
    W_temp[i_idx, j_idx] <- w_val
    W_temp[j_idx, i_idx] <- w_val
  }
  
  cs <- colSums(W_temp)
  cs[cs == 0] <- 1
  M <- W_temp %*% Diagonal(x = 1/cs)
  
  # Power Iteration LOOCV
  preds <- numeric(length(active_idx))
  for (i in seq_along(active_idx)) {
    target <- active_idx[i]
    y_masked <- y_obs
    y_masked[target] <- 0
    y_curr <- y_masked
    for(iter in 1:15) y_curr <- y_masked + alpha_val * as.numeric(M %*% y_curr)
    preds[i] <- y_curr[target]
  }
  
  r_val <- suppressWarnings(cor(preds, y_obs[active_idx], method = "pearson"))
  if(is.na(r_val)) return(1)
  return(-r_val)
}

alpha_opt <- 0.315 # Derived from previous global optimization
init_theta <- edges_df$theta[bridge_idx]

if (file.exists("data/scratch/Theta_I.rds")) {
  cat("Loading cached Level I Micro-Scale Optimization...\n")
  Theta_I <- readRDS("data/scratch/Theta_I.rds")
} else {
  cat("Running L-BFGS-B on 32 cores...\n")
  cl <- makeCluster(32)
  setDefaultCluster(cl)
  clusterExport(cl, c("N", "node_idx", "y_obs", "active_idx", "loss_function_lvl1"))
  clusterEvalQ(cl, { library(Matrix) })
  opt_lvl1 <- optimParallel(
    par = init_theta,
    fn = loss_function_lvl1,
    current_edges = edges_df,
    target_idx = bridge_idx,
    alpha_val = alpha_opt,
    method = "L-BFGS-B",
    lower = rep(0.01, length(bridge_idx)),
    upper = rep(0.99, length(bridge_idx)),
    control = list(maxit = 15) # Reduced for speed in pipeline iteration
  )
  stopCluster(cl)
  
  Theta_I <- opt_lvl1$par
  # Clamp Theta_I to strictly [0,1] to fix cma_es floating point stopflag crash
  Theta_I <- pmax(0, pmin(1, Theta_I))
  cat(sprintf("Level I Convergence. Best Pearson r: %.4f\n", -opt_lvl1$value))
  saveRDS(Theta_I, "data/scratch/Theta_I.rds")
}

cat("\n==============================================================================\n")
cat("Phase 4: Level P Macro-Scale Optimization (sep-CMA-ES over GSEA)\n")
cat("==============================================================================\n")

# Objective: Maximize GSEA running sum for P_B (the sink pathway genes)
loss_function_lvlP <- function(params) {
  params_clamped <- pmax(0, pmin(1, params))
  
  W_temp <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], 
                         x = edges_df$theta, dims = c(N, N))
  W_temp <- W_temp + t(W_temp)
  
  for (k in seq_along(bridge_idx)) {
    idx <- bridge_idx[k]
    i_idx <- node_idx[edges_df$ProtA[idx]]
    j_idx <- node_idx[edges_df$ProtB[idx]]
    w_val <- edges_df$p_ij[idx] * params_clamped[k]
    W_temp[i_idx, j_idx] <- w_val
    W_temp[j_idx, i_idx] <- w_val
  }
  
  cs <- colSums(W_temp)
  cs[cs == 0] <- 1
  M <- W_temp %*% Diagonal(x = 1/cs)
  
  # Forward Steady-State prediction
  y_pred <- y_obs
  for(iter in 1:15) y_pred <- y_obs + alpha_opt * as.numeric(M %*% y_pred)
  
  # Prepare ranked list for GSEA
  names(y_pred) <- nodes
  y_pred <- y_pred[!is.na(names(y_pred)) & !is.na(y_pred)] # Remove any NA named or valued entries
  y_pred_ranked <- sort(y_pred, decreasing = TRUE)
  
  # Fast Native GSEA ES calculation (O(N) without mclapply forks)
  in_path <- names(y_pred_ranked) %in% P_B
  Nh <- sum(in_path)
  Nm <- length(y_pred_ranked) - Nh
  if (Nh == 0 || Nm == 0) {
    es_score <- 0
  } else {
    stats_abs <- abs(y_pred_ranked)
    sum_hits <- sum(stats_abs[in_path])
    if (sum_hits == 0) {
      es_score <- 0
    } else {
      hit_vals <- in_path * (stats_abs / sum_hits)
      miss_vals <- (!in_path) * (1 / Nm)
      run_sum <- cumsum(hit_vals - miss_vals)
      max_dev <- max(run_sum)
      min_dev <- min(run_sum)
      es_score <- if (abs(max_dev) > abs(min_dev)) abs(max_dev) else abs(min_dev)
    }
  }
  
  # Regularization: Penalty for drifting too far from physical prior p_ij
  reg_penalty <- 0.1 * sum((params - edges_df$p_ij[bridge_idx])^2)
  
  return(-(es_score - reg_penalty)) # Minimize negative ES
}

cat("Running sep-CMA-ES Evolution Strategy...\n")
# Start mean at Theta_I (Micro-scale optimum)
opt_lvlP <- cma_es(
  par = Theta_I,
  fn = loss_function_lvlP,
  lower = rep(0, length(bridge_idx)),
  upper = rep(1, length(bridge_idx)),
  control = list(maxit = 100, sigma = 0.1)
)


Theta_P <- opt_lvlP$par

if (is.null(Theta_P)) {
  cat(sprintf("cma_es failed! Message: %s\n", paste(opt_lvlP$message, collapse=" ")))
  cat(sprintf("Diagnosis: cma_es result value: %s\n", opt_lvlP$value))
  cat("Fallback to best point (Theta_I) for pathway macro-scale.\n")
  Theta_P <- Theta_I
}

cat(sprintf("Level P Convergence. Best ES Score: %.4f\n", -opt_lvlP$value))


cat("\n==============================================================================\n")
cat("Phase 5: Empirical Bayes Message Passing\n")
cat("==============================================================================\n")

gamma <- 0.3 # Dampening factor
Theta_opt <- (1 - gamma) * Theta_I + gamma * Theta_P

edges_df$theta[bridge_idx] <- Theta_opt

cat("Optimized Bridge Edges (Theta_I vs Theta_P vs Final):\n")
res_df <- data.frame(
  ProtA = edges_df$ProtA[bridge_idx],
  ProtB = edges_df$ProtB[bridge_idx],
  Prior_p = edges_df$p_ij[bridge_idx],
  Theta_I = Theta_I,
  Theta_P = Theta_P,
  Final_Theta = Theta_opt
)
print(head(res_df))


cat("\n==============================================================================\n")
cat("Phase 6: Mechanism Mapping via S.P.I.N.E. Integration\n")
cat("==============================================================================\n")

# Final Matrix
W_final <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], 
                       x = edges_df$theta, dims = c(N, N))
W_final <- W_final + t(W_final)
cs <- colSums(W_final)
cs[cs == 0] <- 1
M_final <- W_final %*% Diagonal(x = 1/cs)

y_opt <- y_obs
for(iter in 1:15) y_opt <- y_obs + alpha_opt * as.numeric(M_final %*% y_opt)

# Calculate Systemic Deformation Flux and Traversal Cost
edges_df <- edges_df %>%
  mutate(
    y_A = y_opt[match(ProtA, nodes)],
    y_B = y_opt[match(ProtB, nodes)],
    Gradient = abs(y_A - y_B),
    Flux = Gradient * p_ij,
    Systemic_Score = Flux * abs(W_ij),
    Cost = 1 / (Systemic_Score + 1e-6)
  )

cat("Building Cost Graph and tracing Shortest Path (Dijkstra)...\n")
g <- graph_from_data_frame(edges_df %>% dplyr::select(ProtA, ProtB, Cost), directed = FALSE)

# Trace path from Drug Hub (e.g. CLPP) to Sink Hub
sink_genes <- intersect(P_B, V(g)$name)
if(length(sink_genes) > 0 && "CLPP" %in% V(g)$name) {
  # Find closest sink gene to CLPP
  dists <- distances(g, v = "CLPP", to = sink_genes, weights = E(g)$Cost)
  closest_sink <- sink_genes[which.min(dists)]
  
  shortest_path <- shortest_paths(g, from = "CLPP", to = closest_sink, weights = E(g)$Cost)
  path_nodes <- V(g)[shortest_path$vpath[[1]]]$name
  
  cat("\n*** Extracted S.P.I.N.E Mechanism Cascade ***\n")
  cat(paste(path_nodes, collapse = " -> "), "\n")
  
} else {
  cat("No valid path found between CLPP and Sink module.\n")
}

write_csv(edges_df, "data/scratch/himp_optimized_network.csv")
cat("\nHIMP Pipeline Complete. Network saved to scratch/himp_optimized_network.csv\n")
