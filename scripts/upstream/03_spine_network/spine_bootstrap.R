pacman::p_load(tidyverse, Matrix, parallel)
setwd(this.path::here())

cat("Loading data for Topological Bootstrap...\n")
edges_df <- read_rds("../../data/SPINE/spine_edges_scored.rds")
de_res <- read_csv("../../data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)

nodes <- unique(c(edges_df$ProtA, edges_df$ProtB))
N <- length(nodes)
node_idx <- setNames(seq_along(nodes), nodes)

W_full <- sparseMatrix(i = node_idx[edges_df$ProtA], j = node_idx[edges_df$ProtB], x = edges_df$p_ij, dims = c(N, N))
W_full <- W_full + t(W_full)

y_obs <- numeric(N)
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]

alpha <- 0.7 
I <- Diagonal(N)

run_diffusion <- function(W_matrix) {
  cs <- colSums(W_matrix)
  cs[cs == 0] <- 1
  M_mat <- W_matrix %*% Diagonal(x = 1/cs)
  y_pred <- as.numeric(solve(I - alpha * M_mat, y_obs))
  return(mean((y_pred - y_obs)^2))
}

# Top 10 target edges
top_edges_idx <- order(edges_df$W_AB, decreasing = TRUE)[1:10]
n_iter <- 100

cat(sprintf("Running %d bootstrap iterations on 32 cores...\n", n_iter))
t0 <- Sys.time()

# Parallelize over 100 iterations
boot_results <- mclapply(1:n_iter, function(iter) {
  # 1. Topological Noise: Randomly drop 5% of all edges
  drop_mask <- runif(nrow(edges_df)) > 0.05
  # Always keep the top 10 target edges so we can test them
  drop_mask[top_edges_idx] <- TRUE 
  
  W_noise <- sparseMatrix(
    i = node_idx[edges_df$ProtA[drop_mask]], 
    j = node_idx[edges_df$ProtB[drop_mask]], 
    x = edges_df$p_ij[drop_mask], 
    dims = c(N, N)
  )
  W_noise <- W_noise + t(W_noise)
  
  E_base_boot <- run_diffusion(W_noise)
  
  delta_E_vec <- numeric(10)
  for (k in 1:10) {
    idx <- top_edges_idx[k]
    i_idx <- node_idx[edges_df$ProtA[idx]]
    j_idx <- node_idx[edges_df$ProtB[idx]]
    
    W_ko <- W_noise
    W_ko[i_idx, j_idx] <- 0
    W_ko[j_idx, i_idx] <- 0
    
    E_ko_boot <- run_diffusion(W_ko)
    delta_E_vec[k] <- E_ko_boot - E_base_boot
  }
  return(delta_E_vec)
}, mc.cores = 32)

t1 <- Sys.time()
cat("Bootstrap finished in", as.numeric(difftime(t1, t0, units="secs")), "seconds.\n")

# Combine results
boot_mat <- do.call(rbind, boot_results)
mean_delta <- colMeans(boot_mat)
sd_delta <- apply(boot_mat, 2, sd)
ci_lower <- mean_delta - 1.96 * sd_delta
ci_upper <- mean_delta + 1.96 * sd_delta

# Create summary dataframe
boot_df <- edges_df[top_edges_idx, ] %>%
  mutate(
    Delta_E_mean = mean_delta,
    Delta_E_lower = ci_lower,
    Delta_E_upper = ci_upper,
    Analytical_Score = p_ij * abs_W_AB,
    Edge_Name = paste(ProtA, ProtB, sep = "-")
  )

write_rds(boot_df, "../../data/SPINE/spine_bootstrap_results.rds")
cat("Saved to data/spine_bootstrap_results.rds\n")
