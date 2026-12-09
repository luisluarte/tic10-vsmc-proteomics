# ==============================================================================
# S.P.I.N.E. Framework - Phase 2: Predictive KEGG Model & Ablation
# ==============================================================================
pacman::p_load(
  tidyverse,
  Matrix,
  parallel
)

setwd(this.path::here())

# Load Scored Edges and DE data
cat("Loading scored edges and DE data...\n")
edges_df <- read_rds("../../data/SPINE/spine_edges_scored.rds")
de_res <- read_csv("../../data/DE_analysis.csv", show_col_types = FALSE) %>%
  distinct(ID, logFC) %>%
  rename(SYMBOL = ID)

# 1. Build Directed Mechanism Matrix (M)
nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)

node_idx <- setNames(seq_along(nodes), nodes)

cat("Building Network Diffusion Matrix...\n")
W <- sparseMatrix(
  i = node_idx[edges_df$ProtA],
  j = node_idx[edges_df$ProtB],
  x = edges_df$p_ij,
  dims = c(N, N)
)
W <- W + t(W)

alpha <- 0.7 
I <- Diagonal(N)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

run_diffusion <- function(y_initial, W_matrix) {
  cs <- colSums(W_matrix)
  cs[cs == 0] <- 1
  M_mat <- W_matrix %*% Diagonal(x = 1/cs)
  
  y_pred <- as.numeric(solve(I - alpha * M_mat, y_initial))
  mse <- mean((y_pred - y_initial)^2)
  return(mse)
}

E_base <- run_diffusion(y_obs, W)
cat(sprintf("Baseline Model Error (E_base): %.6f\n", E_base))

# 3. Synthetic Knockout (Ablation) - Top 10 W_AB filtering (TESTING)
cat("Filtering to top 10 edges by Robust Coupling Score (W_AB) for ablation (TESTING)...\n")
top_edges_idx <- order(edges_df$W_AB, decreasing = TRUE)[1:10]

t0 <- Sys.time()
# Fork parallelization (Linux native)
res <- mclapply(top_edges_idx, function(k) {
  W_ablated <- W
  i_idx <- node_idx[edges_df$ProtA[k]]
  j_idx <- node_idx[edges_df$ProtB[k]]
  
  W_ablated[i_idx, j_idx] <- 0
  W_ablated[j_idx, i_idx] <- 0
  
  E_ko <- run_diffusion(y_obs, W_ablated)
  return(E_ko - E_base)
}, mc.cores = 32)

t1 <- Sys.time()
cat(sprintf("Top 1000 ablation completed in %.1f seconds.\n", as.numeric(difftime(t1, t0, units="secs"))))

edges_df$Delta_E <- NA
edges_df$Delta_E[top_edges_idx] <- unlist(res)

write_rds(edges_df, "../../data/SPINE/spine_edges_ablated.rds")
cat("\nPhase 2 Complete: Synthetic ablation impacts calculated and saved.\n")
